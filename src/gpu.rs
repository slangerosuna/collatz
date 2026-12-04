use anyhow::{Context, Result, ensure};
use std::{sync::mpsc, time::Duration};

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    params: wgpu::Buffer,
    output: wgpu::Buffer,
    staging: wgpu::Buffer,
    capacity: usize,
    pub name: String,
}

impl Gpu {
    pub fn new(capacity: usize) -> Result<Self> {
        pollster::block_on(Self::init(capacity))
    }

    async fn init(capacity: usize) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .context("no Vulkan GPU available; install the GPU driver or use --backend cpu")?;
        let info = adapter.get_info();
        ensure!(
            info.device_type != wgpu::DeviceType::Cpu,
            "Vulkan adapter is software rendering, not hardware acceleration"
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Collatz compute"),
                ..Default::default()
            })
            .await?;
        ensure!(
            capacity > 0 && capacity <= u32::MAX as usize,
            "invalid GPU batch size"
        );
        let size = capacity as u64 * 4;
        let limits = device.limits();
        ensure!(
            size <= limits.max_storage_buffer_binding_size as u64 && size <= limits.max_buffer_size,
            "batch exceeds GPU buffer limits"
        );
        ensure!(
            capacity.div_ceil(4096) <= limits.max_compute_workgroups_per_dimension as usize,
            "batch exceeds GPU dispatch limit"
        );
        let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("exact semigroup membership"),
            source: wgpu::ShaderSource::Wgsl(include_str!("main.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("semigroup pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = errors.pop().await {
            anyhow::bail!("GPU shader: {error}");
        }
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = buffer(
            "parameters",
            32,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let output = buffer(
            "results",
            size,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let staging = buffer(
            "readback",
            size,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("semigroup bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            device,
            queue,
            pipeline,
            bindings,
            params,
            output,
            staging,
            capacity,
            name: format!("{} ({:?})", info.name, info.backend),
        })
    }

    pub fn classify(&self, start: u64, results: &mut [u32]) -> Result<()> {
        if results.is_empty() {
            return Ok(());
        }
        ensure!(
            results.len() <= self.capacity,
            "GPU batch exceeds allocated capacity"
        );
        ensure!(
            start.checked_add(results.len() as u64 - 1).is_some(),
            "range overflow"
        );
        let residues = crate::membership::residues(start);
        let params = [
            start as u32,
            (start >> 32) as u32,
            results.len() as u32,
            residues[0] as u32,
            residues[1] as u32,
            0,
            0,
            0,
        ];
        let bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.queue.write_buffer(&self.params, 0, &bytes);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups(results.len().div_ceil(4096) as u32, 1, 1);
        }
        let size = results.len() as u64 * 4;
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.staging, 0, size);
        let submission = self.queue.submit([encoder.finish()]);
        let slice = self.staging.slice(..size);
        let (send, receive) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(60)),
        })?;
        receive.recv_timeout(Duration::from_secs(5))??;
        {
            let mapped = slice.get_mapped_range();
            for (destination, bytes) in results.iter_mut().zip(mapped.as_chunks::<4>().0) {
                *destination = u32::from_le_bytes(*bytes);
            }
        }
        self.staging.unmap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn shader_validates_without_a_gpu() {
        let module = wgpu::naga::front::wgsl::parse_str(include_str!("main.wgsl")).unwrap();
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    #[ignore = "requires a hardware Vulkan adapter; run on the target GPU"]
    fn gpu_matches_cpu() {
        let gpu = super::Gpu::new(16385).unwrap();
        for start in [
            0,
            crate::membership::BASE - 1,
            u32::MAX as u64 - 16,
            190_692_761_478,
            crate::membership::BASE + crate::membership::CONDUCTOR - 64,
            u64::MAX - 16384,
        ] {
            for count in [1, 31, 32, 33, 4095, 4096, 4097, 16385] {
                let mut actual = vec![0; count];
                gpu.classify(start, &mut actual).unwrap();
                let expected: Vec<_> = (0..count)
                    .map(|i| u32::from(crate::membership::valid(start + i as u64)))
                    .collect();
                assert_eq!(actual, expected, "start={start}, count={count}");
            }
        }
    }
}

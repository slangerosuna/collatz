// Exact integer arithmetic: x is represented by (low, high) u32 limbs.
// One invocation handles 32 consecutive values, amortizing modular arithmetic.
struct Params {
    start: vec2<u32>,
    count: u32,
    residue1: u32,
    residue2: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

fn add_small(a: vec2<u32>, b: u32) -> vec2<u32> {
    let lo = a.x + b;
    return vec2(lo, a.y + select(0u, 1u, lo < a.x));
}
fn ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x >= b.x);
}
fn multiply(a: u32, b: u32) -> vec2<u32> {
    let lo = (a & 65535u) * (b & 65535u);
    let mid1 = (a >> 16u) * (b & 65535u) + (lo >> 16u);
    let mid2 = (a & 65535u) * (b >> 16u) + (mid1 & 65535u);
    return vec2((mid2 << 16u) | (lo & 65535u),
        (a >> 16u) * (b >> 16u) + (mid1 >> 16u) + (mid2 >> 16u));
}
// Inputs and moduli are < 2^27, so additions cannot overflow.
fn mul_mod(a: u32, b: u32, modulus: u32) -> u32 {
    var x = a % modulus;
    var y = b;
    var result = 0u;
    while y != 0u {
        if (y & 1u) != 0u { result = (result + x) % modulus; }
        x = (x + x) % modulus;
        y >>= 1u;
    }
    return result;
}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let first = id.x * 32u;
    if first >= params.count { return; }
    var b1 = (params.residue1 + mul_mod(first, 111457u, 301994u)) % 301994u;
    var b2 = (params.residue2 + mul_mod(first, 6306641u, 17087915u)) % 17087915u;
    for (var j = 0u; j < 32u && first + j < params.count; j++) {
        let x = add_small(params.start, first + j);
        var accepted = false;
        if ge(x, vec2(17087915u, 0u)) {
            let k = vec2(x.x - 17087915u, x.y - select(0u, 1u, x.x < 17087915u));
            accepted = ge(k, multiply(b1, 17087915u)) || ge(k, multiply(b2, 85137581u));
        }
        output[first + j] = select(0u, 1u, accepted);
        b1 += 111457u;
        if b1 >= 301994u { b1 -= 301994u; }
        b2 += 6306641u;
        if b2 >= 17087915u { b2 -= 17087915u; }
    }
}

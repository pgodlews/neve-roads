// Standalone benchmark for scripts/benchmark_wind.py. This reads a 3 × 256 × 16
// f32 dictionary in little-endian order followed by 16-byte exposure profiles.
// The inner loop traverses centroids for vectorisation on the target CPU.
use std::io::{self, Read, Write};
use std::time::Instant;

fn main() -> io::Result<()> {
    let mut buffer = Vec::new();
    io::stdin().read_to_end(&mut buffer)?;
    let (book, rows) = buffer.split_at(3 * 256 * 16 * 4);
    let mut vectors = [[[0_f32; 256]; 16]; 3];
    for (i, b) in book.chunks_exact(4).enumerate() {
        vectors[i / 4096][i % 16][i / 16 % 256] = f32::from_le_bytes(b.try_into().unwrap());
    }
    let mut output = vec![0_u8; rows.len() / 16 * 3];
    for _ in 0..4 {
        let start = Instant::now();
        for (row, codes) in rows.chunks_exact(16).zip(output.chunks_exact_mut(3)) {
            let mut residual = [0_f32; 16];
            for (dst, &v) in residual.iter_mut().zip(row) {
                *dst = v as f32;
            }
            for (code, v) in codes.iter_mut().zip(vectors.iter()) {
                let mut sum = [0_f32; 256];
                for j in 0..16 {
                    let x = residual[j];
                    for i in 0..256 {
                        let d = x - v[j][i];
                        sum[i] += d * d;
                    }
                }
                let mut m = f32::INFINITY;
                for &s in &sum {
                    m = m.min(s);
                }
                let best = sum.iter().position(|&s| s == m).unwrap();
                *code = best as u8;
                for j in 0..16 {
                    residual[j] -= v[j][best];
                }
            }
        }
        std::hint::black_box(&output);
        eprintln!("{}", start.elapsed().as_secs_f64());
    }
    io::stdout().write_all(&output)
}

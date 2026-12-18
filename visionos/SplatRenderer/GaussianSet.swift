import Foundation
import Metal

/// GPU-resident Gaussians in SPG4 layout (docs/INTERCHANGE_SPEC.md): static rgb/opacity, per-frame f16 means/scales/quats.
public final class GaussianSet {
    public let count: Int          // N
    public let frames: Int         // T
    public let fps: Float
    public let frameBuffer: MTLBuffer   // T * N * 10 halves
    public let rgbBuffer: MTLBuffer     // N*3 floats
    public let opacityBuffer: MTLBuffer // N floats
    public let shBuffer: MTLBuffer      // N*9 floats (degree-1 SH rest) or 16-byte dummy
    public let shDegree: Int
    public var gpuBytes: Int { frameBuffer.length + rgbBuffer.length + opacityBuffer.length + shBuffer.length }

    public enum LoadError: Error { case badMagic, truncated }

    public init(spg4 data: Data, device: MTLDevice) throws {
        guard data.count >= 24, data.prefix(4) == Data("SPG4".utf8) else { throw LoadError.badMagic }
        func u32(_ o: Int) -> UInt32 { data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt32.self) } }
        let n = Int(u32(8)), t = Int(u32(12)); let fps = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 16, as: Float.self) }
        let need = 24 + n * 16 + t * n * 20
        guard data.count >= need else { throw LoadError.truncated }
        count = n; frames = t; self.fps = fps
        func buf(_ range: Range<Int>) -> MTLBuffer {
            data.subdata(in: range).withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: range.count, options: .storageModeShared)! }
        }
        rgbBuffer = buf(24..<(24 + n * 12)); opacityBuffer = buf((24 + n * 12)..<(24 + n * 16))
        frameBuffer = buf((24 + n * 16)..<need)
        shBuffer = device.makeBuffer(length: 16, options: .storageModeShared)!; shDegree = 0
    }

    /// Synthetic load for benchmarking: replicate frame 0 with jitter up to `target` Gaussians (NOT a quality result).
    public static func synthetic(from base: GaussianSet, target: Int, device: MTLDevice) -> GaussianSet {
        GaussianSet(replicating: base, target: target, device: device)
    }

    private init(replicating b: GaussianSet, target: Int, device: MTLDevice) {
        let n = target, nb = b.count
        let src = b.frameBuffer.contents().bindMemory(to: Float16.self, capacity: nb * 10)
        let rs = b.rgbBuffer.contents().bindMemory(to: Float.self, capacity: nb * 3)
        let os = b.opacityBuffer.contents().bindMemory(to: Float.self, capacity: nb)
        let fb = device.makeBuffer(length: n * 20, options: .storageModeShared)!
        let rb = device.makeBuffer(length: n * 12, options: .storageModeShared)!
        let ob = device.makeBuffer(length: n * 4, options: .storageModeShared)!
        let d = fb.contents().bindMemory(to: Float16.self, capacity: n * 10)
        let r = rb.contents().bindMemory(to: Float.self, capacity: n * 3), o = ob.contents().bindMemory(to: Float.self, capacity: n)
        var rng = SystemRandomNumberGenerator()
        let shrink = Float(sqrt(Double(nb) / Double(n)))
        for i in 0..<n {
            let s = i % nb
            for k in 0..<3 {
                d[i * 3 + k] = Float16(Float(src[s * 3 + k]) + Float.random(in: -0.0015...0.0015, using: &rng))
                d[n * 3 + i * 3 + k] = Float16(Float(src[nb * 3 + s * 3 + k]) * shrink)
                r[i * 3 + k] = rs[s * 3 + k]
            }
            for k in 0..<4 { d[n * 6 + i * 4 + k] = src[nb * 6 + s * 4 + k] }
            o[i] = os[s]
        }
        count = n; frames = 1; fps = b.fps; frameBuffer = fb; rgbBuffer = rb; opacityBuffer = ob
        shBuffer = device.makeBuffer(length: 16, options: .storageModeShared)!; shDegree = 0
    }
}

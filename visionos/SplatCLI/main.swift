import Foundation
import Metal
import simd

// usage: splatcli render <spg4> <cam.json> <out.f32> [frame]
//        splatcli bench  <spg4> <w> <h> [stereo]
//        splatcli adaptive
func die(_ s: String) -> Never { FileHandle.standardError.write(Data((s + "\n").utf8)); exit(1) }
guard let device = MTLCreateSystemDefaultDevice() else { die("no Metal device") }
let args = CommandLine.arguments
guard args.count >= 2 else { die("usage") }

func loadCam(_ path: String) -> SplatView {
    let j = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [String: Any]
    let v = (j["view"] as! [Double]).map { Float($0) }          // row-major 4x4
    var m = simd_float4x4()
    for r in 0..<4 { for c in 0..<4 { m[c][r] = v[r * 4 + c] } }
    return SplatView(worldToCamera: m, fx: Float(j["fx"] as! Double), fy: Float(j["fy"] as! Double), cx: Float(j["cx"] as! Double), cy: Float(j["cy"] as! Double),
                     width: j["W"] as! Int, height: j["H"] as! Int)
}
func makeTarget(_ w: Int, _ h: Int) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
    d.usage = [.renderTarget, .shaderRead]; d.storageMode = .shared
    return device.makeTexture(descriptor: d)!
}

switch args[1] {
case "render":
    let set = try GaussianSet(spg4: Data(contentsOf: URL(fileURLWithPath: args[2])), device: device)
    let cam = loadCam(args[3]); let tex = makeTarget(cam.width, cam.height)
    let r = try SplatRenderer(device: device)
    let cb = r.encode(set: set, frame: args.count > 5 ? Int(args[5])! : 0, views: [cam], targets: [RenderTarget(texture: tex)], activeCount: set.count)
    cb.commit(); cb.waitUntilCompleted()
    if let e = cb.error { die("GPU error: \(e)") }
    var half = [Float16](repeating: 0, count: cam.width * cam.height * 4)
    tex.getBytes(&half, bytesPerRow: cam.width * 8, from: MTLRegionMake2D(0, 0, cam.width, cam.height), mipmapLevel: 0)
    let f = half.map { Float($0) }
    f.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: args[4])) }
    print("rendered \(set.count) gaussians, gpu \(r.lastGPUMilliseconds) ms")

case "sequence":
    // splatcli sequence <spg4> <path.json>  -> raw rgb24 frames on stdout (composited over bg). path.json: {W,H,fx,fy,cx,cy,bg:[r,g,b],frames:[{frame:Int,view:[16 row-major]}]}
    let set = try GaussianSet(spg4: Data(contentsOf: URL(fileURLWithPath: args[2])), device: device)
    let j = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: args[3]))) as! [String: Any]
    let W = j["W"] as! Int, H = j["H"] as! Int
    let bg = (j["bg"] as! [Double]).map { Float($0) }
    let tex = makeTarget(W, H); let r = try SplatRenderer(device: device)
    var half = [Float16](repeating: 0, count: W * H * 4); var rgb = [UInt8](repeating: 0, count: W * H * 3)
    var total = 0.0; var n = 0
    for fr in j["frames"] as! [[String: Any]] {
        let v = (fr["view"] as! [Double]).map { Float($0) }; var m = simd_float4x4()
        for rr in 0..<4 { for c in 0..<4 { m[c][rr] = v[rr * 4 + c] } }
        let cam = SplatView(worldToCamera: m, fx: Float(j["fx"] as! Double), fy: Float(j["fy"] as! Double), cx: Float(j["cx"] as! Double), cy: Float(j["cy"] as! Double), width: W, height: H)
        let cb = r.encode(set: set, frame: fr["frame"] as! Int, views: [cam], targets: [RenderTarget(texture: tex)], activeCount: set.count)
        cb.commit(); cb.waitUntilCompleted(); if let e = cb.error { die("GPU error: \(e)") }
        total += r.lastGPUMilliseconds; n += 1
        tex.getBytes(&half, bytesPerRow: W * 8, from: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0)
        for i in 0..<(W * H) {
            let a = Float(half[i * 4 + 3])
            for c in 0..<3 { let x = Float(half[i * 4 + c]) + (1 - a) * bg[c]; rgb[i * 3 + c] = UInt8(max(0, min(255, x * 255 + 0.5))) }
        }
        rgb.withUnsafeBytes { FileHandle.standardOutput.write(Data($0)) }
    }
    FileHandle.standardError.write(Data("sequence: \(n) frames \(W)x\(H), mean GPU \(total / Double(max(n, 1))) ms\n".utf8))
case "bench":
    let base = try GaussianSet(spg4: Data(contentsOf: URL(fileURLWithPath: args[2])), device: device)
    let w = Int(args[3])!, h = Int(args[4])!; let stereo = args.count > 5 && args[5] == "stereo"
    let fov = args.count > 6 ? Double(args[6])! : 28.0
    let f = Float(0.5 * Double(h) / tan(fov * .pi / 360.0))
    // camera 0.85 m in front of the head looking at it (GNM canonical: head centre ~ (0,0.25,0.07), face looks +z)
    func view(eyeX: Float) -> SplatView {
        let eye = SIMD3<Float>(eyeX, 0.25, 0.92), tgt = SIMD3<Float>(0, 0.25, 0.07)
        let z = simd_normalize(tgt - eye), x = simd_normalize(simd_cross(z, SIMD3(0, 1, 0))), y = simd_cross(z, x)
        var m = simd_float4x4(1)
        m.columns.0 = SIMD4(x.x, y.x, z.x, 0); m.columns.1 = SIMD4(x.y, y.y, z.y, 0); m.columns.2 = SIMD4(x.z, y.z, z.z, 0)
        m.columns.3 = SIMD4(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        return SplatView(worldToCamera: m, fx: f, fy: f, cx: Float(w) / 2, cy: Float(h) / 2, width: w, height: h)
    }
    let views = stereo ? [view(eyeX: -0.032), view(eyeX: 0.032)] : [view(eyeX: 0)]
    let r = try SplatRenderer(device: device)
    let texs = views.map { _ in makeTarget(w, h) }
    print("device: \(device.name)  \(w)x\(h) \(stereo ? "stereo" : "mono") vertical FOV \(fov) deg (Mac GPU; NOT Vision Pro)")
    print("count, gpu_ms_median, gpu_ms_p95, fps_equiv, gpu_MB")
    for n in [15_000, 50_000, 150_000, 500_000, 1_000_000] {
        let set = n <= base.count ? base : GaussianSet.synthetic(from: base, target: n, device: device)
        var ts: [Double] = []
        for i in 0..<70 {
            let cb = r.encode(set: set, frame: 0, views: views, targets: texs.map { RenderTarget(texture: $0) }, activeCount: n)
            cb.commit(); cb.waitUntilCompleted()
            if i >= 10 { ts.append(r.lastGPUMilliseconds) }
        }
        ts.sort()
        print(String(format: "%d, %.2f, %.2f, %.0f, %.0f", n, ts[ts.count / 2], ts[Int(Double(ts.count) * 0.95)], 1000 / ts[ts.count / 2], Double(set.gpuBytes + r.gpuBytes) / 1e6))
    }

case "adaptive":
    // closed-loop check against a simulated cost model: ms = 0.5 + count * k, with a mid-run load spike
    var ab = AdaptiveBudget(tier: .ultra)
    var log: [String] = []
    var k = 4.0e-6   // 1M -> 4.5 ms
    for frame in 0..<200 {
        if frame == 60 { k = 3.0e-5 }      // 7x slower (e.g. thermal/other load): 1M -> 30 ms
        if frame == 140 { k = 4.0e-6 }
        let ms = 0.5 + Double(ab.current) * k
        ab.update(gpuMs: ms)
        if frame % 20 == 0 || frame == 61 { log.append(String(format: "frame %3d  ms %.2f  budget -> %d", frame, ms, ab.current)) }
    }
    log.forEach { print($0) }
    let ok = 0.5 + Double(ab.current) * 4.0e-6 < ab.targetMs && ab.current > 500_000
    print("final budget \(ab.current), target \(String(format: "%.2f", ab.targetMs)) ms ->", ok ? "PASS (recovered after spike)" : "FAIL")
    exit(ok ? 0 : 2)
default: die("unknown mode")
}

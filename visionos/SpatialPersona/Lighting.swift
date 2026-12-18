import RealityKit
import SwiftUI
import CoreGraphics
import simd

/// Environment lighting presets. Each is a procedurally painted equirectangular HDR-style sky (no downloaded assets) used as image-based lighting,
/// plus a shadow-casting directional key light. Affects the lit PBR skin mesh; point/Gaussian representations are unlit baked colour by design.
enum LightingPreset: String, CaseIterable, Identifiable, Codable {
    case studio = "Studio softbox", daylight = "Daylight window", sunset = "Sunset", night = "Night (cool)", flat = "Neutral flat"
    var id: String { rawValue }

    private struct Blob { var u: CGFloat; var v: CGFloat; var r: CGFloat; var c: (CGFloat, CGFloat, CGFloat); var gain: CGFloat }
    private var sky: (top: (CGFloat, CGFloat, CGFloat), horizon: (CGFloat, CGFloat, CGFloat), ground: (CGFloat, CGFloat, CGFloat)) {
        switch self {
        case .studio:   return ((0.10, 0.10, 0.12), (0.14, 0.14, 0.16), (0.05, 0.05, 0.06))
        case .daylight: return ((0.45, 0.62, 0.95), (0.85, 0.88, 0.92), (0.30, 0.26, 0.22))
        case .sunset:   return ((0.18, 0.20, 0.45), (0.95, 0.50, 0.25), (0.14, 0.09, 0.08))
        case .night:    return ((0.02, 0.03, 0.08), (0.06, 0.09, 0.18), (0.02, 0.02, 0.03))
        case .flat:     return ((0.55, 0.55, 0.55), (0.55, 0.55, 0.55), (0.45, 0.45, 0.45))
        }
    }
    private var blobs: [Blob] {
        switch self {
        case .studio:   return [Blob(u: 0.40, v: 0.28, r: 0.10, c: (1, 0.97, 0.92), gain: 4), Blob(u: 0.62, v: 0.35, r: 0.08, c: (0.75, 0.85, 1), gain: 2), Blob(u: 0.0, v: 0.2, r: 0.07, c: (1, 1, 1), gain: 2)]
        case .daylight: return [Blob(u: 0.30, v: 0.33, r: 0.12, c: (1, 0.98, 0.9), gain: 5)]
        case .sunset:   return [Blob(u: 0.35, v: 0.46, r: 0.08, c: (1, 0.6, 0.3), gain: 6)]
        case .night:    return [Blob(u: 0.7, v: 0.25, r: 0.06, c: (0.5, 0.65, 1), gain: 2)]
        case .flat:     return []
        }
    }
    var keyColor: (Float, Float, Float) {
        switch self { case .studio: return (1, 0.97, 0.92); case .daylight: return (1, 0.96, 0.88); case .sunset: return (1, 0.62, 0.35); case .night: return (0.55, 0.65, 1); case .flat: return (1, 1, 1) }
    }
    var keyStrength: Float { switch self { case .studio: return 2200; case .daylight: return 3000; case .sunset: return 1800; case .night: return 500; case .flat: return 600 } }

    /// 512x256 equirectangular image (u around the horizon, v from zenith down).
    func equirect() -> CGImage {
        let W = 512, H = 256; let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let ctx = CGContext(data: nil, width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4, space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        let s = sky
        func col(_ c: (CGFloat, CGFloat, CGFloat), _ k: CGFloat = 1) -> CGColor { CGColor(red: min(1, c.0 * k), green: min(1, c.1 * k), blue: min(1, c.2 * k), alpha: 1) }
        let g = CGGradient(colorsSpace: cs, colors: [col(s.top), col(s.horizon), col(s.ground)] as CFArray, locations: [0, 0.5, 1])!
        ctx.drawLinearGradient(g, start: CGPoint(x: 0, y: CGFloat(H)), end: CGPoint(x: 0, y: 0), options: [])
        for b in blobs {
            let rg = CGGradient(colorsSpace: cs, colors: [col(b.c, b.gain), col(b.c, 0)] as CFArray, locations: [0, 1])!
            for dx in [-CGFloat(W), 0, CGFloat(W)] {      // wrap horizontally
                ctx.drawRadialGradient(rg, startCenter: CGPoint(x: b.u * CGFloat(W) + dx, y: (1 - b.v) * CGFloat(H)), startRadius: 0,
                                       endCenter: CGPoint(x: b.u * CGFloat(W) + dx, y: (1 - b.v) * CGFloat(H)), endRadius: b.r * CGFloat(W), options: [])
            }
        }
        return ctx.makeImage()!
    }
}

/// Image-based light + shadow-casting directional key attached under an avatar root. Receivers are set on the avatar's model entities.
@MainActor
final class LightRig {
    let entity = Entity()
    private let ibl = Entity(), key = Entity()
    private var preset: LightingPreset?
    private var envCache: [LightingPreset: EnvironmentResource] = [:]
    private var intensity: Float = -1, yaw: Float = .nan
    private var busy = false

    init() {
        entity.name = "lightRig"; entity.addChild(ibl); entity.addChild(key)
        key.components.set(DirectionalLightComponent(color: .white, intensity: 2000))
        key.components.set(DirectionalLightComponent.Shadow(maximumDistance: 3, depthBias: 2))
        key.position = [0, 0.6, 0.6]
    }
    var iblEntity: Entity { ibl }

    func update(preset p: LightingPreset, intensity i: Float, yaw y: Float) {
        if p != preset, !busy {
            busy = true; let target = p
            Task { @MainActor in
                if envCache[target] == nil { envCache[target] = try? await EnvironmentResource(equirectangular: target.equirect()) }
                if let env = envCache[target] { ibl.components.set(ImageBasedLightComponent(source: .single(env), intensityExponent: log2(max(0.05, intensity)))) }
                preset = target; self.intensity = -1; self.yaw = .nan; busy = false
            }
        }
        guard let cur = preset else { return }
        if i != intensity {
            intensity = i
            if var c = ibl.components[ImageBasedLightComponent.self] { c.intensityExponent = log2(max(0.05, i)); ibl.components.set(c) }
            let k = cur.keyColor
            key.components.set(DirectionalLightComponent(color: .init(red: CGFloat(k.0), green: CGFloat(k.1), blue: CGFloat(k.2), alpha: 1), intensity: cur.keyStrength * i))
        }
        if y != yaw {
            yaw = y
            ibl.orientation = simd_quatf(angle: y, axis: [0, 1, 0])
            key.look(at: .zero, from: [sin(y) * 0.8, 0.7, cos(y) * 0.8], relativeTo: entity)
        }
    }
}

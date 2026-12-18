import RealityKit
import SwiftUI

/// AirPods Pro + charging case (procedurally modelled in Blender: product/make_airpods.py; an approximation, not Apple's CAD).
/// Parts: case_body, case_lid (hinged), bud_left, bud_right. Auto-expansion pulls them apart and swings the lid open.
enum ProductKind { case airpods, iphone }

@MainActor
final class ProductController {
    let kind: ProductKind
    init(kind: ProductKind = .airpods) { self.kind = kind }
    let assembly = Assembly()
    var ready = false
    private(set) var loadError: String?
    private(set) var expansionInfo = ""
    static let partTitles: [String: String] = ["camera_plateau": "Camera plateau", "back_glass": "Ceramic Shield back", "vapor_chamber": "Vapor chamber", "aluminum_frame": "Aluminum unibody frame", "oled_display": "Super Retina XDR display", "front_glass": "Ceramic Shield 2 front", "bottom_enclosure": "Bottom enclosure", "bottom_insert": "Bottom insert", "battery": "Battery (illustrative)", "logic_board": "Logic board (illustrative)", "top_enclosure": "Top enclosure (lid)", "lid_retention_magnet": "Lid retention magnet", "hinge": "Hinge", "bud_left": "Left earbud", "bud_right": "Right earbud"]

    static func modelURL(_ k: ProductKind = .airpods) -> URL? {
        Bundle.main.url(forResource: "SampleAssets", withExtension: nil)?.appendingPathComponent(k == .iphone ? "iphone18pro/iphone18pro.usdz" : "airpods-pro/airpods_pro.usdz")
    }
    /// Names that should look like glass when the case/body is shown see-through.
    var ghostParts: [String] { kind == .iphone ? ["front_glass", "oled_display", "back_glass", "aluminum_frame"] : ["top_enclosure", "bottom_enclosure"] }
    /// Content scale / vertical offset (metres) so the model reads at about 0.3-0.4 m.
    var contentScale: Float { kind == .iphone ? 3.4 : 4.8 }

    func build() async {
        guard let url = Self.modelURL(kind) else { loadError = "model not bundled"; return }
        do {
            let model = try await Entity(contentsOf: url)
            let a = assembly
            // Anything under the USD root that is a named part becomes a manipulable child; everything else (hinge pin, LED...) rides with the body.
            // Named sub-assemblies of the CAD (the same breakdown Apple's session uses for AirPods Pro).
            let names = kind == .iphone ? ["camera_plateau", "back_glass", "battery", "logic_board", "vapor_chamber", "aluminum_frame", "oled_display", "front_glass"] : ["bottom_enclosure", "bottom_insert", "battery", "logic_board", "top_enclosure", "lid_retention_magnet", "hinge", "bud_left", "bud_right"]
            var found: [String: Entity] = [:]
            for n in names { if let e = model.findEntity(named: n) { found[n] = e } }
            guard found[kind == .iphone ? "aluminum_frame" : "bottom_enclosure"] != nil else { loadError = "parts not found in USDZ"; return }
            // children sit exactly where the file defines them (overlapping until expanded); keep world transforms when re-parenting
            for n in names { if let e = found[n] { let t = e.transformMatrix(relativeTo: model); e.removeFromParent(); e.transform = Transform(matrix: t) } }
            let size: Float = kind == .iphone ? 3.4 : 4.0
            a.content.scale = [size, size, size]
            a.content.position = [0, (kind == .iphone ? -0.0044 : -0.0226) * size, 0]
            for n in names { if let e = found[n] { e.name = n; a.add(e, rest: e.position, direction: .zero) } }
            // Autoexpansion axis from volume-weighted variance (Apple's method), ranks along it, eased by the Assembly.
            let r = kind == .iphone
                ? a.configureAutoExpansion(gap: 0.0145, tol: 0.0002, forceAxis: 2, order: ["camera_plateau", "back_glass", "battery", "logic_board", "vapor_chamber", "aluminum_frame", "oled_display", "front_glass"])
                : a.configureAutoExpansion(gap: 0.0085)
            expansionInfo = "axis \(["x", "y", "z"][r.axis]) · variance \(String(format: "%.1e/%.1e/%.1e", r.variance.x, r.variance.y, r.variance.z))"
            if kind == .airpods { for n in ["top_enclosure", "lid_retention_magnet"] { if let p = found[n] { a.articulation.append((part: p, axis: [1, 0, 0], maxAngle: -.pi * 0.58, from: 0, to: 1)) } } }
            if kind == .iphone, let g = found["front_glass"] {      // clear-ish pane so the OLED shows through
                func walk(_ e: Entity) {
                    if let me = e as? ModelEntity, var mc = me.model {
                        mc.materials = mc.materials.map { m -> any RealityKit.Material in
                            guard var pbr = m as? PhysicallyBasedMaterial else { return m }
                            pbr.blending = .transparent(opacity: .init(floatLiteral: 0.12)); return pbr
                        }
                        me.model = mc
                    }
                    for c in e.children { walk(c) }
                }
                walk(g)
            }
            ready = true
        } catch { loadError = "\(error)" }
    }

    func tick(state: AppModel) { if ready { assembly.update(state) } }
}

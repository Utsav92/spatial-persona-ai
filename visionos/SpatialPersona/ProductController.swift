import RealityKit
import SwiftUI

/// AirPods Pro + charging case (procedurally modelled in Blender: product/make_airpods.py; an approximation, not Apple's CAD).
/// Parts: case_body, case_lid (hinged), bud_left, bud_right. Auto-expansion pulls them apart and swings the lid open.
@MainActor
final class ProductController {
    let assembly = Assembly()
    var ready = false
    private(set) var loadError: String?
    private(set) var expansionInfo = ""
    static let partTitles: [String: String] = ["bottom_enclosure": "Bottom enclosure", "bottom_insert": "Bottom insert", "battery": "Battery (illustrative)", "logic_board": "Logic board (illustrative)", "top_enclosure": "Top enclosure (lid)", "lid_retention_magnet": "Lid retention magnet", "hinge": "Hinge", "bud_left": "Left earbud", "bud_right": "Right earbud"]

    static func modelURL() -> URL? {
        Bundle.main.url(forResource: "SampleAssets", withExtension: nil)?.appendingPathComponent("airpods-pro/airpods_pro.usdz")
    }

    func build() async {
        guard let url = Self.modelURL() else { loadError = "airpods_pro.usdz not bundled"; return }
        do {
            let model = try await Entity(contentsOf: url)
            let a = assembly
            // Anything under the USD root that is a named part becomes a manipulable child; everything else (hinge pin, LED...) rides with the body.
            // Named sub-assemblies of the CAD (the same breakdown Apple's session uses for AirPods Pro).
            let names = ["bottom_enclosure", "bottom_insert", "battery", "logic_board", "top_enclosure", "lid_retention_magnet", "hinge", "bud_left", "bud_right"]
            var found: [String: Entity] = [:]
            for n in names { if let e = model.findEntity(named: n) { found[n] = e } }
            guard found["bottom_enclosure"] != nil else { loadError = "parts not found in USDZ"; return }
            // children sit exactly where the file defines them (overlapping until expanded); keep world transforms when re-parenting
            for n in names { if let e = found[n] { let t = e.transformMatrix(relativeTo: model); e.removeFromParent(); e.transform = Transform(matrix: t) } }
            let size: Float = 4.0
            a.content.scale = [size, size, size]
            a.content.position = [0, -0.0226 * size, 0]
            for n in names { if let e = found[n] { e.name = n; a.add(e, rest: e.position, direction: .zero) } }
            // Autoexpansion axis from volume-weighted variance (Apple's method), ranks along it, eased by the Assembly.
            let r = a.configureAutoExpansion(gap: 0.0085)
            expansionInfo = "axis \(["x", "y", "z"][r.axis]) · variance \(String(format: "%.1e/%.1e/%.1e", r.variance.x, r.variance.y, r.variance.z))"
            for n in ["top_enclosure", "lid_retention_magnet"] { if let p = found[n] { a.articulation.append((part: p, axis: [1, 0, 0], maxAngle: -.pi * 0.58, from: 0, to: 1)) } }
            ready = true
        } catch { loadError = "\(error)" }
    }

    func tick(state: AppModel) { if ready { assembly.update(state) } }
}

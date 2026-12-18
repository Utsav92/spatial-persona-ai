import SwiftUI

/// Lighting + manipulation hierarchy + auto-expansion + clipping + collaboration. Shared by every viewer section.
struct CommonControls: View {
    @Environment(AppModel.self) private var model
    var explode = true          // auto-expansion / explode controls apply to the AirPods + case only
    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading, spacing: 8) {
            Divider()
            Text("Environment lighting").font(.headline)
            Picker("Preset", selection: $m.lighting) { ForEach(LightingPreset.allCases) { Text($0.rawValue).tag($0) } }
            Text("Intensity \(m.lightIntensity, specifier: "%.2f")×").font(.caption); Slider(value: $m.lightIntensity, in: 0.2...3)
            Text("Light direction").font(.caption); Slider(value: $m.lightYaw, in: -3.14...3.14)

            Divider()
            Text("Manipulation").font(.headline)
            Toggle("Parts independently (open assembly)", isOn: $m.assemblyOpen).font(.caption)
            if explode {
                Button { m.autoExpand = true; m.expansionTarget = m.expansionTarget > 0.5 ? 0 : 1 } label: {
                    Label(m.expansionTarget > 0.5 ? "Close" : "Open (auto-expand)", systemImage: m.expansionTarget > 0.5 ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                }.font(.caption)
                Text("Expansion \(Int(m.expansion * 100))%").font(.caption)
                Slider(value: Binding(get: { Double(m.expansion) }, set: { m.autoExpand = false; m.expansion = Float($0) }), in: 0...1)
                Text("Lid hinge \(Int(m.lidOpen * 100))%").font(.caption)
                Slider(value: Binding(get: { Double(m.lidOpen) }, set: { m.lidOpen = Float($0) }), in: 0...1)
            }
            Text(explode ? "One tap opens the assembly along its widest axis. Pinch-grab to move/rotate; two-hand pinch to scale." : "Pinch-grab to move/rotate; two-hand pinch to scale.").font(.caption2).foregroundStyle(.secondary)

            Divider()
            Toggle("Clipping plane", isOn: $m.clipEnabled).font(.headline)
            if m.clipEnabled {
                Picker("Axis", selection: $m.clipAxis) { Text("X").tag(0); Text("Y").tag(1); Text("Z").tag(2) }.pickerStyle(.segmented)
                Slider(value: $m.clipPos, in: 0...1); Toggle("Flip side", isOn: $m.clipFlip).font(.caption)
            }

            Divider()
            HStack { Image(systemName: "shareplay"); Text(model.collab.statusText).font(.caption) }
            HStack {
                Button("Share with FaceTime") { Task { await model.collab.start() } }
                if case .active = model.collab.status { Button("Leave") { model.collab.leave() } }
            }.font(.caption)
        }
    }
}

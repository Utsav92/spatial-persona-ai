import Foundation

public enum QualityTier: String, CaseIterable {
    case low = "Low", medium = "Medium", high = "High", ultra = "Ultra"
    /// Brief: Low 50k, Medium 150k, High 500k, Ultra 1M+.
    public var gaussianBudget: Int { switch self { case .low: 50_000; case .medium: 150_000; case .high: 500_000; case .ultra: 1_000_000 } }
}

/// Closed-loop point budget driven by *measured* GPU time. Multiplicative decrease when over budget, slow increase when comfortably under.
public struct AdaptiveBudget {
    public var tier: QualityTier { didSet { ceiling = min(ceiling, tier.gaussianBudget); current = min(current, ceiling) } }
    public var targetMs: Double
    public var floorCount = 5_000
    public private(set) var current: Int
    public private(set) var emaMs: Double = 0
    private var ceiling: Int
    private var cooldown = 0

    public init(tier: QualityTier, targetFPS: Double = 90, headroom: Double = 0.8) {
        self.tier = tier; targetMs = 1000 / targetFPS * headroom; ceiling = tier.gaussianBudget; current = ceiling
    }
    public mutating func setCeiling(_ n: Int) { ceiling = n; current = min(current, n) }

    /// Feed one measured frame time; returns the budget to use for the next frame.
    @discardableResult
    public mutating func update(gpuMs: Double) -> Int {
        emaMs = emaMs == 0 ? gpuMs : 0.85 * emaMs + 0.15 * gpuMs
        if cooldown > 0 { cooldown -= 1; return current }
        if emaMs > targetMs {
            // scale by how far over budget we are (cost ~ linear in count), at most -30% per step
            let f = max(0.7, min(0.95, targetMs / emaMs))
            current = max(floorCount, Int(Double(current) * f)); cooldown = 3; emaMs *= f   // predicted time at the new budget
        } else if emaMs < 0.7 * targetMs, current < ceiling {
            current = min(ceiling, Int(Double(current) * 1.10) + 1000); cooldown = 3; emaMs *= 1.10
        }
        return current
    }

    /// Distance LOD: splat count shrinks with the square of distance beyond `reference` (apparent size), clamped to [25%,100%].
    public static func lodFactor(distance: Float, reference: Float = 1.0) -> Float {
        let r = reference / max(distance, 0.05); return max(0.25, min(1.0, r * r * 1.0))
    }
}

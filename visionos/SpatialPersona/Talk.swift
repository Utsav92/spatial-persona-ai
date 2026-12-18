import SwiftUI
import AVFoundation
import Observation

/// Talk Studio: text or microphone -> local backend (/chat: Whisper -> Qwen -> Kokoro voice + phoneme-timed visemes) -> audio playback while the GNM
/// expression weights are sampled from the AUDIO CLOCK (player.currentTime), so lips cannot drift from the voice.
struct TalkTurn: Decodable {
    var heard: String?; var reply: String; var fps: Double; var weights: [String: [Float]]; var phonemes: [[PhonemeField]]?; var engine: String?
    var audio_url: String?; var timing: [String: Double]?
    enum PhonemeField: Decodable { case s(String), d(Double)
        init(from d: Decoder) throws { let c = try d.singleValueContainer(); if let x = try? c.decode(Double.self) { self = .d(x) } else { self = .s(try c.decode(String.self)) } } }
}

@MainActor @Observable
final class TalkModel {
    var baseURL = UserDefaults.standard.string(forKey: "apiurl") ?? "http://127.0.0.1:8000"
    var text = "Hi! Tell me something about yourself."
    var voice = "af_heart"; var speed = 1.0
    var status = "Idle"; var heard = ""; var reply = ""; var engine = ""; var currentPhoneme = ""
    var busy = false
    var speaking = false
    var recording = false

    private var player: AVAudioPlayer?; private var recorder: AVAudioRecorder?; private var driver: Task<Void, Never>?
    private var phon: [(String, Double, Double)] = []

    static let voices = [("af_heart", "Heart (US, f)"), ("af_bella", "Bella (US, f)"), ("af_nicole", "Nicole (US, f)"), ("am_adam", "Adam (US, m)"), ("am_michael", "Michael (US, m)"), ("bf_emma", "Emma (UK, f)"), ("bm_george", "George (UK, m)")]

    // MARK: offline demo line (bundled; synthesised on the Mac with the same pipeline)
    func playDemo(_ m: AppModel) {
        guard let dir = Bundle.main.url(forResource: "SampleAssets", withExtension: nil)?.appendingPathComponent("talk-demo"),
              let data = try? Data(contentsOf: dir.appendingPathComponent("turn.json")), let t = try? JSONDecoder().decode(TalkTurn.self, from: data),
              let wav = try? Data(contentsOf: dir.appendingPathComponent("reply.wav")) else { status = "Demo line not bundled"; return }
        heard = "(bundled demo)"; play(t, wav: wav, m)
    }

    // MARK: server round trip
    func send(_ m: AppModel) { Task { await request(["text": text, "voice": voice, "speed": speed], path: "/chat", m) } }

    private func request(_ body: [String: Any], path: String, raw: Data? = nil, _ m: AppModel) async {
        busy = true; status = "Thinking…"; defer { busy = false }
        do {
            var r = URLRequest(url: URL(string: baseURL + path)!); r.httpMethod = "POST"; r.timeoutInterval = 120
            if let raw { r.httpBody = raw; r.setValue("audio/wav", forHTTPHeaderField: "Content-Type") }
            else { r.httpBody = try JSONSerialization.data(withJSONObject: body); r.setValue("application/json", forHTTPHeaderField: "Content-Type") }
            let (d, resp) = try await URLSession.shared.data(for: r)
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else { status = "Server error \((resp as? HTTPURLResponse)?.statusCode ?? 0)"; return }
            let t = try JSONDecoder().decode(TalkTurn.self, from: d)
            guard let au = t.audio_url, let (wav, _) = try? await URLSession.shared.data(from: URL(string: baseURL + au)!) else { status = "No audio"; return }
            heard = t.heard ?? ""; play(t, wav: wav, m)
        } catch { status = "Backend unreachable at \(baseURL): start it with `uvicorn spatial_persona.api.server:app` (\(error.localizedDescription))" }
    }

    // MARK: playback + lip sync
    private func play(_ t: TalkTurn, wav: Data, _ m: AppModel) {
        stop(m)
        do {
            try? AVAudioSession.sharedInstance().setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker]); try? AVAudioSession.sharedInstance().setActive(true)
            let p = try AVAudioPlayer(data: wav); player = p
            reply = t.reply; engine = t.engine ?? ""
            phon = (t.phonemes ?? []).compactMap { a in
                guard a.count == 3, case .s(let c) = a[0], case .d(let s) = a[1], case .d(let e) = a[2] else { return nil }; return (c, s, e) }
            let names = m.selected?.blendNames ?? []
            let idx = Dictionary(uniqueKeysWithValues: names.enumerated().map { ($1, $0) })
            let tracks: [(Int, [Float])] = t.weights.compactMap { k, v in idx[k].map { ($0, v) } }
            let n = names.count, fps = t.fps
            m.liveExpression = true; m.playing = false
            p.prepareToPlay(); p.play(); speaking = true; status = "Speaking"
            driver = Task { @MainActor [weak self] in
                while let self, let pl = self.player, pl.isPlaying {
                    let f = pl.currentTime * fps; let i = Int(f); let u = Float(f - Double(i))
                    var w = [Float](repeating: 0, count: n)
                    for (k, v) in tracks where i + 1 < v.count { w[k] = v[i] * (1 - u) + v[i + 1] * u }
                    m.weights = w
                    let tt = pl.currentTime; self.currentPhoneme = self.phon.first { $0.1 <= tt && tt < $0.2 }?.0 ?? ""
                    try? await Task.sleep(nanoseconds: 8_000_000)
                }
                self?.finish(m)
            }
        } catch { status = "Audio error: \(error.localizedDescription)" }
    }
    private func finish(_ m: AppModel) { speaking = false; currentPhoneme = ""; status = "Idle"; m.weights = Array(repeating: 0, count: m.selected?.blendNames.count ?? 0) }
    func stop(_ m: AppModel) { driver?.cancel(); player?.stop(); player = nil; if speaking { finish(m) } }

    // MARK: microphone (optional; needs a signed build / device mic)
    func toggleRecord(_ m: AppModel) {
        if recording {
            recorder?.stop(); recording = false
            if let u = recorder?.url, let d = try? Data(contentsOf: u) { Task { await request([:], path: "/chat/voice", raw: d, m) } }
            return
        }
        AVAudioApplication.requestRecordPermission { ok in Task { @MainActor in
            guard ok else { self.status = "Microphone permission denied"; return }
            do {
                try AVAudioSession.sharedInstance().setCategory(.playAndRecord, mode: .default); try AVAudioSession.sharedInstance().setActive(true)
                let u = FileManager.default.temporaryDirectory.appendingPathComponent("mic.wav")
                let s: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16000, AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false]
                self.recorder = try AVAudioRecorder(url: u, settings: s); self.recorder?.record(); self.recording = true; self.status = "Listening… tap again to send"
            } catch { self.status = "Cannot record: \(error.localizedDescription)" }
        } }
    }
}

struct TalkControls: View {
    @Environment(AppModel.self) private var model
    @State private var talk = TalkModel()
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Local voice chat: Whisper → Qwen → Kokoro voice, lips timed from the voice's own phoneme durations. Nothing leaves this Mac.").font(.caption2).foregroundStyle(.secondary)
            TextField("Say something", text: $talk.text, axis: .vertical).textFieldStyle(.roundedBorder).lineLimit(1...3)
            HStack {
                Button { talk.send(model) } label: { Label("Send", systemImage: "paperplane.fill") }.disabled(talk.busy || talk.speaking)
                Button { talk.toggleRecord(model) } label: { Label(talk.recording ? "Stop" : "Mic", systemImage: talk.recording ? "stop.circle.fill" : "mic.fill") }.disabled(talk.busy || talk.speaking)
                Button("Demo line") { talk.playDemo(model) }.disabled(talk.busy || talk.speaking)
                if talk.speaking { Button("Stop") { talk.stop(model) } }
            }.font(.caption)
            Picker("Voice", selection: $talk.voice) { ForEach(TalkModel.voices, id: \.0) { Text($0.1).tag($0.0) } }.font(.caption)
            Text("Speed \(talk.speed, specifier: "%.2f")×").font(.caption); Slider(value: $talk.speed, in: 0.8...1.2)
            HStack { Circle().fill(talk.speaking ? .green : (talk.busy ? .orange : .gray)).frame(width: 8, height: 8); Text(talk.status).font(.caption) }
            if talk.speaking { Text("phoneme: \(talk.currentPhoneme)").font(.caption.monospaced()) }
            if !talk.heard.isEmpty { Text("Heard: \(talk.heard)").font(.caption2).foregroundStyle(.secondary) }
            if !talk.reply.isEmpty { Text(talk.reply).font(.callout) }
            if !talk.engine.isEmpty { Text(talk.engine).font(.caption2).foregroundStyle(.secondary) }
        }
        .onAppear {
            let ud = UserDefaults.standard      // debug hooks: -talkdemo 1 (bundled line)  -talksend "text" (real server round trip)
            if ud.string(forKey: "talkdemo") == "1" { talk.playDemo(model) }
            else if let t = ud.string(forKey: "talksend") { talk.text = t; talk.send(model) }
        }
    }
}

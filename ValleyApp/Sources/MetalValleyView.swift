import CoreMotion
import QuartzCore
import SwiftUI
import UIKit

/// Shared observable bridge between the 60/120 Hz Metal renderer and the minimal SwiftUI HUD.
final class ValleyController: ObservableObject {
    @Published var flying: Bool = false
    @Published var hour: Float = 9.2
    @Published var timePaused: Bool = false
    @Published var gyroEnabled: Bool = false
    @Published var audioMuted: Bool = false
    @Published var headTrackingEnabled: Bool = true
    @Published var spatialHeadTracking: Bool = false
    @Published var autoGlide: Bool = false
    @Published var fps: Int = 0
    @Published var displayMaxFps: Int = 60
    @Published var displayLiveHz: Int = 60
    @Published var frameIntervalMs: Float = 0.0
    @Published var renderSubmitMs: Float = 0.0
    @Published var edrHeadroom: Float = 1.0
    @Published var lowPowerMode: Bool = ProcessInfo.processInfo.isLowPowerModeEnabled
    @Published var ready: Bool = false

    weak var metalView: ValleyMetalUIView?
    let audio = AmbientAudioEngine()

    init() {
        audio.onHeadTrackingChanged = { [weak self] active in
            self?.spatialHeadTracking = active
        }
    }

    func setFlying(_ value: Bool) {
        flying = value
        metalView?.setFlying(value)
        UIImpactFeedbackGenerator(style: .soft).impactOccurred()
    }

    func setHour(_ value: Float) {
        hour = value
        metalView?.setHour(value)
    }

    func setTimePaused(_ value: Bool) {
        timePaused = value
        metalView?.setTimePaused(value)
    }

    func toggleGyro() {
        gyroEnabled.toggle()
        metalView?.setGyroEnabled(gyroEnabled)
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }

    func toggleAudio() {
        audioMuted.toggle()
        audio.setMuted(audioMuted)
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }

    func toggleHeadTracking() {
        headTrackingEnabled.toggle()
        audio.setHeadTrackingEnabled(headTrackingEnabled)
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }

    func toggleAutoGlide() {
        autoGlide.toggle()
        metalView?.setAutoGlide(autoGlide)
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }
}

struct MetalValleyView: UIViewRepresentable {
    @ObservedObject var controller: ValleyController
    var onUserInteraction: () -> Void

    func makeUIView(context: Context) -> ValleyContainerUIView {
        let container = ValleyContainerUIView(controller: controller, onUserInteraction: onUserInteraction)
        controller.metalView = container.metalView
        return container
    }

    func updateUIView(_ uiView: ValleyContainerUIView, context: Context) {}
}

/// Hosts the leaf CAMetalLayer view with a sibling transparent thumb-ring overlay so
/// CAMetalLayer never carries sublayers (preserving Metal direct-to-display scanout).
final class ValleyContainerUIView: UIView {
    let metalView: ValleyMetalUIView
    private let thumbOverlay = ThumbRingOverlayView()

    init(controller: ValleyController, onUserInteraction: @escaping () -> Void) {
        metalView = ValleyMetalUIView(
            controller: controller,
            thumbOverlay: thumbOverlay,
            onUserInteraction: onUserInteraction
        )
        super.init(frame: .zero)
        backgroundColor = .black
        metalView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        thumbOverlay.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        addSubview(metalView)
        addSubview(thumbOverlay)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    override func layoutSubviews() {
        super.layoutSubviews()
        metalView.frame = bounds
        thumbOverlay.frame = bounds
    }
}

final class ThumbRingOverlayView: UIView {
    private let ringOuter = CAShapeLayer()
    private let ringThumb = CAShapeLayer()

    override init(frame: CGRect) {
        super.init(frame: frame)
        isUserInteractionEnabled = false
        backgroundColor = .clear
        isHidden = true

        ringOuter.fillColor = UIColor.white.withAlphaComponent(0.06).cgColor
        ringOuter.strokeColor = UIColor.white.withAlphaComponent(0.32).cgColor
        ringOuter.lineWidth = 1.5
        layer.addSublayer(ringOuter)

        ringThumb.fillColor = UIColor.white.withAlphaComponent(0.45).cgColor
        layer.addSublayer(ringThumb)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    func show(origin: CGPoint, current: CGPoint) {
        isHidden = false
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let r: CGFloat = 52
        ringOuter.path = UIBezierPath(ovalIn: CGRect(x: origin.x - r, y: origin.y - r, width: r * 2, height: r * 2)).cgPath
        let tr: CGFloat = 18
        ringThumb.path = UIBezierPath(ovalIn: CGRect(x: current.x - tr, y: current.y - tr, width: tr * 2, height: tr * 2)).cgPath
        CATransaction.commit()
    }

    func hide() {
        isHidden = true
    }
}

/// Full-bleed CAMetalLayer UIView driven by CADisplayLink with natural Walk & Fly touch controls:
/// - Drag anywhere on the right/upper area to look around smoothly (with subtle inertia)
/// - Touch & drag on the lower-left area to walk/strafe (a subtle translucent ring appears only while touching)
/// - Two-finger vertical drag in Fly mode to soar up or descend gently
/// - Double-tap anywhere to toggle serene hands-free gliding / strolling
final class ValleyMetalUIView: UIView {
    override class var layerClass: AnyClass { CAMetalLayer.self }

    /// Cap Metal backing pixels at 2.2M so folded stays full 2x Retina and unfolded stays sharp (~1.6x) without hitting 3.4M fill-rate.
    private static let maxDisplayPixels: CGFloat = 2_200_000.0

    private let controller: ValleyController
    private weak var thumbOverlay: ThumbRingOverlayView?
    private let onUserInteraction: () -> Void

    private var handle: OpaquePointer?
    private var isInitializing: Bool = false
    private var displayLink: CADisplayLink?
    private var appliedTargetFps: Int = 0
    private var lastTimestamp: CFTimeInterval = 0
    private var presentedTimestamps: [CFTimeInterval] = []
    private var lastHudPush: CFTimeInterval = 0
    private var didReportReady: Bool = false
    private let renderQueue = DispatchQueue(label: "com.exact3.valley.render", qos: .userInteractive)
    private let renderBusyLock = NSLock()
    private var isRendering: Bool = false
    private var pendingResize: (UInt32, UInt32)?
    private var pendingLookDx: Float = 0
    private var pendingLookDy: Float = 0

    // Touch tracking (supports simultaneous move thumb + look thumb seamlessly!)
    private var moveTouch: UITouch?
    private var moveOrigin: CGPoint = .zero
    private var moveInput: CGPoint = .zero // x = right, y = forward

    private var lookTouch: UITouch?
    private var lookLast: CGPoint = .zero
    private var lookVel: CGPoint = .zero

    private var flyVertInput: Float = 0.0
    private var autoGlide: Bool = false

    // Optional CoreMotion gentle gyro look
    private let motionManager = CMMotionManager()
    private var gyroEnabled: Bool = false
    private var gyroRefYaw: Double?
    private var gyroRefPitch: Double?

    init(
        controller: ValleyController,
        thumbOverlay: ThumbRingOverlayView,
        onUserInteraction: @escaping () -> Void
    ) {
        self.controller = controller
        self.thumbOverlay = thumbOverlay
        self.onUserInteraction = onUserInteraction
        super.init(frame: .zero)
        isMultipleTouchEnabled = true
        backgroundColor = .black

        if let metalLayer = layer as? CAMetalLayer {
            metalLayer.contentsScale = min(UIScreen.main.nativeScale, 2.0)
            metalLayer.isOpaque = true
        }

        let doubleTap = UITapGestureRecognizer(target: self, action: #selector(handleDoubleTap))
        doubleTap.numberOfTapsRequired = 2
        addGestureRecognizer(doubleTap)

        let twoFingerPan = UIPanGestureRecognizer(target: self, action: #selector(handleAltitudePan(_:)))
        twoFingerPan.minimumNumberOfTouches = 2
        twoFingerPan.maximumNumberOfTouches = 2
        addGestureRecognizer(twoFingerPan)

        let nc = NotificationCenter.default
        nc.addObserver(self, selector: #selector(handleDisplayEnvironmentChanged), name: .NSProcessInfoPowerStateDidChange, object: nil)
        nc.addObserver(self, selector: #selector(handleDisplayEnvironmentChanged), name: UIApplication.didBecomeActiveNotification, object: nil)
        nc.addObserver(self, selector: #selector(handleDisplayEnvironmentChanged), name: UIScreen.modeDidChangeNotification, object: nil)
    }

    private func effectiveScale(for size: CGSize) -> CGFloat {
        let native = window?.screen.nativeScale ?? UIScreen.main.nativeScale
        let area = max(size.width * size.height, 1.0)
        let budgetScale = sqrt(Self.maxDisplayPixels / area)
        return max(1.0, min(native, 2.0, budgetScale))
    }

    private func currentDisplayMaxFps() -> Int {
        let hwMax = max(window?.screen.maximumFramesPerSecond ?? UIScreen.main.maximumFramesPerSecond, 30)
        if ProcessInfo.processInfo.isLowPowerModeEnabled {
            return min(hwMax, 60)
        }
        return hwMax
    }

    private func updateDisplayLinkFrameRate(force: Bool = false) {
        let maxFps = currentDisplayMaxFps()
        let lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
        if let link = displayLink, force || appliedTargetFps != maxFps {
            appliedTargetFps = maxFps
            let f = Float(maxFps)
            link.preferredFrameRateRange = CAFrameRateRange(minimum: f, maximum: f, preferred: f)
        }
        if controller.displayMaxFps != maxFps || controller.lowPowerMode != lowPower {
            controller.displayMaxFps = maxFps
            controller.lowPowerMode = lowPower
        }
    }

    @objc private func handleDisplayEnvironmentChanged() {
        DispatchQueue.main.async { [weak self] in
            self?.updateDisplayLinkFrameRate(force: true)
        }
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        if window != nil {
            updateDisplayLinkFrameRate(force: true)
            startEngineIfReady()
        } else {
            stopEngine()
        }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let scale = effectiveScale(for: bounds.size)
        layer.contentsScale = scale
        updateDisplayLinkFrameRate()
        let pw = UInt32(max(64, Int((bounds.width * scale).rounded())))
        let ph = UInt32(max(64, Int((bounds.height * scale).rounded())))
        if let metalLayer = layer as? CAMetalLayer {
            metalLayer.drawableSize = CGSize(width: CGFloat(pw), height: CGFloat(ph))
        }
        if handle != nil || isInitializing {
            renderBusyLock.lock()
            pendingResize = (pw, ph)
            renderBusyLock.unlock()
        } else if window != nil && bounds.width > 16 && bounds.height > 16 {
            startEngineIfReady()
        }
    }

    private func startEngineIfReady() {
        guard handle == nil, !isInitializing, bounds.width > 16, bounds.height > 16 else { return }
        guard let vpakUrl = Bundle.main.url(forResource: "valley", withExtension: "vpak"),
              let iblUrl = Bundle.main.url(forResource: "valley", withExtension: "ibl") else {
            NSLog("ValleyMetalUIView: missing bundled valley.vpak or valley.ibl")
            return
        }

        isInitializing = true
        let scale = effectiveScale(for: bounds.size)
        layer.contentsScale = scale
        let pw = UInt32(max(64, Int((bounds.width * scale).rounded())))
        let ph = UInt32(max(64, Int((bounds.height * scale).rounded())))
        let viewPtr = Unmanaged.passUnretained(self).toOpaque()
        let vpakPath = vpakUrl.path
        let iblPath = iblUrl.path

        // Create the CAMetalLayer surface + WgpuDevice on the main thread (UIKit requires
        // MainThreadMarker for UIView -> CAMetalLayer access; takes ~5 ms).
        guard let gpuPtr = valley_create_gpu_uikit(viewPtr, pw, ph) else {
            isInitializing = false
            NSLog("ValleyMetalUIView: valley_create_gpu_uikit returned null")
            return
        }

        // Load vpak, upload ASTC textures, and compile Metal pipelines off the main UI thread
        // so the app launches instantaneously with zero main-thread hitch.
        renderQueue.async { [weak self] in
            guard let self else {
                valley_destroy_gpu(gpuPtr)
                return
            }
            let created = vpakPath.withCString { vpakCStr in
                iblPath.withCString { iblCStr in
                    valley_create_from_gpu(gpuPtr, vpakCStr, iblCStr, pw, ph)
                }
            }
            DispatchQueue.main.async { [weak self] in
                guard let self else {
                    if let c = created { valley_destroy(c) }
                    return
                }
                self.isInitializing = false
                guard self.window != nil, let h = created else {
                    if let c = created {
                        self.renderQueue.async { valley_destroy(c) }
                    }
                    NSLog("ValleyMetalUIView: valley_create_uikit returned null or view detached")
                    return
                }
                self.handle = h
                self.controller.audio.start()

                let link = CADisplayLink(target: self, selector: #selector(self.tickFrame(_:)))
                self.displayLink = link
                self.appliedTargetFps = 0
                self.updateDisplayLinkFrameRate(force: true)
                link.add(to: .main, forMode: .common)
                self.lastTimestamp = 0
            }
        }
    }

    private func stopEngine() {
        isInitializing = false
        displayLink?.invalidate()
        displayLink = nil
        appliedTargetFps = 0
        motionManager.stopDeviceMotionUpdates()
        controller.audio.stop()
        if let h = handle {
            handle = nil
            renderQueue.sync {
                presentedTimestamps.removeAll()
                lastHudPush = 0
                didReportReady = false
                valley_destroy(h)
            }
        }
    }

    @objc private func tickFrame(_ link: CADisplayLink) {
        guard let h = handle else { return }
        updateDisplayLinkFrameRate()
        renderBusyLock.lock()
        if isRendering {
            renderBusyLock.unlock()
            return
        }
        isRendering = true
        let resizeTo = pendingResize
        pendingResize = nil
        renderBusyLock.unlock()

        let maxFps = currentDisplayMaxFps()
        let slotDuration = link.targetTimestamp - link.timestamp
        let liveDisplayHz: Int = slotDuration > 0.001
            ? max(1, Int((1.0 / slotDuration).rounded()))
            : maxFps

        let dt: Float
        if lastTimestamp == 0 {
            dt = 1.0 / Float(maxFps)
        } else {
            dt = Float(min(max(link.timestamp - lastTimestamp, 0.001), 0.1))
        }
        lastTimestamp = link.timestamp

        var lookDx: Float = pendingLookDx
        var lookDy: Float = pendingLookDy
        pendingLookDx = 0
        pendingLookDy = 0
        if lookTouch == nil && (abs(lookVel.x) > 1e-4 || abs(lookVel.y) > 1e-4) {
            lookDx += Float(lookVel.x) * dt
            lookDy += Float(lookVel.y) * dt
            let damp = CGFloat(exp(-8.5 * dt))
            lookVel.x *= damp
            lookVel.y *= damp
        }

        var gyroDy: Float? = nil
        var gyroDp: Float? = nil
        if gyroEnabled, let att = motionManager.deviceMotion?.attitude {
            if gyroRefYaw == nil {
                gyroRefYaw = att.yaw
                gyroRefPitch = att.pitch
            }
            gyroDy = -Float((att.yaw - (gyroRefYaw ?? 0)) * 0.45)
            gyroDp = Float((att.pitch - (gyroRefPitch ?? 0)) * 0.35)
        }

        let fwd: Float = moveTouch != nil ? Float(moveInput.y) : (autoGlide ? 0.62 : 0.0)
        let right: Float = moveTouch != nil ? Float(moveInput.x) : 0.0
        let up: Float = flyVertInput
        let edrHeadroom = Float(window?.screen.currentEDRHeadroom ?? UIScreen.main.currentEDRHeadroom)

        renderQueue.async { [weak self] in
            guard let self else { return }
            if let (rw, rh) = resizeTo {
                valley_resize(h, rw, rh)
            }
            if lookDx != 0 || lookDy != 0 {
                valley_look_delta(h, lookDx, lookDy)
            }
            if let gdy = gyroDy, let gdp = gyroDp {
                valley_set_gyro(h, gdy, gdp)
            }
            valley_set_edr_headroom(h, edrHeadroom)
            valley_set_move(h, fwd, right, up)

            var telem = ValleyFrameTelemetry()
            valley_frame(h, dt, &telem)
            self.controller.audio.update(telemetry: telem)

            self.renderBusyLock.lock()
            self.isRendering = false
            self.renderBusyLock.unlock()

            let now = CACurrentMediaTime()
            self.presentedTimestamps.append(now)
            let cutoff = now - 0.5
            while self.presentedTimestamps.count > 2 && self.presentedTimestamps[1] < cutoff {
                self.presentedTimestamps.removeFirst()
            }

            let becameReady = telem.ready && !self.didReportReady
            if becameReady {
                self.didReportReady = true
            }
            if becameReady || (now - self.lastHudPush) >= 0.25 {
                self.lastHudPush = now
                var measuredFps = 0
                var intervalMs: Float = 0.0
                if self.presentedTimestamps.count >= 2,
                   let first = self.presentedTimestamps.first,
                   let last = self.presentedTimestamps.last {
                    let span = last - first
                    if span > 0.01 {
                        let fpsVal = Double(self.presentedTimestamps.count - 1) / span
                        measuredFps = max(1, Int(fpsVal.rounded()))
                        intervalMs = Float(1000.0 / fpsVal)
                    }
                }
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    if becameReady && !self.controller.ready {
                        self.controller.ready = true
                    }
                    self.controller.hour = telem.hour
                    if measuredFps > 0 {
                        self.controller.fps = measuredFps
                        self.controller.frameIntervalMs = intervalMs
                    }
                    self.controller.renderSubmitMs = telem.frame_ms
                    self.controller.displayLiveHz = liveDisplayHz
                    self.controller.displayMaxFps = maxFps
                    self.controller.edrHeadroom = edrHeadroom
                }
            }
        }
    }

    // --- Natural Touch Controls ---

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        onUserInteraction()
        for touch in touches {
            let pt = touch.location(in: self)
            // Lower-left quadrant initiates smooth thumb walking/gliding; anywhere else looks around!
            let inMoveZone = pt.x < bounds.width * 0.44 && pt.y > bounds.height * 0.48
            if inMoveZone && moveTouch == nil {
                moveTouch = touch
                moveOrigin = pt
                moveInput = .zero
                showThumbRing(origin: pt, current: pt)
            } else if lookTouch == nil {
                lookTouch = touch
                lookLast = pt
                lookVel = .zero
            }
        }
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard handle != nil else { return }
        for touch in touches {
            let pt = touch.location(in: self)
            if touch === moveTouch {
                let maxR: CGFloat = 56.0
                let dx = pt.x - moveOrigin.x
                let dy = moveOrigin.y - pt.y // pushing thumb up moves forward!
                let dist = hypot(dx, dy)
                let clamped = min(dist, maxR)
                let scale = dist > 1e-3 ? clamped / dist : 0
                moveInput = CGPoint(x: (dx * scale) / maxR, y: (dy * scale) / maxR)
                showThumbRing(
                    origin: moveOrigin,
                    current: CGPoint(x: moveOrigin.x + dx * scale, y: moveOrigin.y - dy * scale)
                )
            } else if touch === lookTouch {
                let dx = pt.x - lookLast.x
                let dy = pt.y - lookLast.y
                lookLast = pt
                let sens: Float = 0.0052
                pendingLookDx += Float(dx) * sens
                pendingLookDy += Float(dy) * sens
                lookVel = CGPoint(x: dx * CGFloat(sens) * 32.0, y: dy * CGFloat(sens) * 32.0)
            }
        }
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        clearTouches(touches)
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        clearTouches(touches)
    }

    private func clearTouches(_ touches: Set<UITouch>) {
        for touch in touches {
            if touch === moveTouch {
                moveTouch = nil
                moveInput = .zero
                hideThumbRing()
            }
            if touch === lookTouch {
                lookTouch = nil
            }
        }
    }

    @objc private func handleDoubleTap() {
        controller.toggleAutoGlide()
    }

    @objc private func handleAltitudePan(_ gesture: UIPanGestureRecognizer) {
        guard controller.flying else {
            flyVertInput = 0
            return
        }
        switch gesture.state {
        case .began, .changed:
            let vy = Float(-gesture.velocity(in: self).y / 500.0)
            flyVertInput = max(-1.0, min(1.0, vy))
        default:
            flyVertInput = 0
        }
    }

    private func showThumbRing(origin: CGPoint, current: CGPoint) {
        thumbOverlay?.show(origin: origin, current: current)
    }

    private func hideThumbRing() {
        thumbOverlay?.hide()
    }

    // --- Controller commands ---

    func setFlying(_ value: Bool) {
        if let h = handle {
            renderQueue.async { valley_set_fly(h, value) }
        }
        if !value { flyVertInput = 0 }
    }

    func setHour(_ value: Float) {
        if let h = handle {
            renderQueue.async { valley_set_hour(h, value) }
        }
    }

    func setTimePaused(_ value: Bool) {
        if let h = handle {
            renderQueue.async { valley_set_time_paused(h, value) }
        }
    }

    func setAutoGlide(_ value: Bool) {
        autoGlide = value
    }

    func setGyroEnabled(_ enabled: Bool) {
        gyroEnabled = enabled
        gyroRefYaw = nil
        gyroRefPitch = nil
        if enabled && motionManager.isDeviceMotionAvailable {
            motionManager.deviceMotionUpdateInterval = 1.0 / Double(min(currentDisplayMaxFps(), 100))
            motionManager.startDeviceMotionUpdates()
        } else {
            motionManager.stopDeviceMotionUpdates()
            if let h = handle {
                renderQueue.async { valley_set_gyro(h, 0, 0) }
            }
        }
    }

    func setFlyVertical(_ value: Float) {
        flyVertInput = value
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
        stopEngine()
    }
}

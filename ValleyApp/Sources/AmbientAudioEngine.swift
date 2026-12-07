import AVFoundation
import CoreMotion
import Foundation
import os

/// Snapshot copied from the render thread to the real-time audio render callbacks via a
/// non-blocking `os_unfair_lock_trylock` (zero priority inversion, zero audio-thread allocation).
private struct SpatialAudioSnapshot {
    var riverDist: Float = 12.0
    var riverOcclusion: Float = 0.0
    var windGust: Float = 0.42
    var altitude: Float = 1.8
    var dayFactor: Float = 1.0
    var nightFactor: Float = 0.0
    var moveSpeed: Float = 0.0
    var birdDoppler: Float = 1.0
    var birdDist: Float = 18.0
    var deerDist: Float = 14.0
    var flying: Bool = false
    var birdIsSongbird: Bool = true
    var birdFlapping: Bool = false
    var deerWalking: Bool = false
    var deerState: UInt8 = 0
    var muted: Bool = false
}

/// Fast, allocation-free inline DSP state for the 4 mono 3D emitters.
private struct RiverDSP {
    var rng: UInt32 = 0x1234_5678
    var p0: Float = 0
    var p1: Float = 0
    var p2: Float = 0
    var bedLP: Float = 0
    var airLP: Float = 0
    // Two resonant bubble/splash biquad states
    var b1y1: Float = 0
    var b1y2: Float = 0
    var b2y1: Float = 0
    var b2y2: Float = 0
    var lfoPhase: Float = 0
    var smoothGain: Float = 0
    var smoothCutoff: Float = 0.25
}

private struct WindDSP {
    var rng: UInt32 = 0x9E37_79B9
    var p0: Float = 0
    var p1: Float = 0
    var p2: Float = 0
    var pineLP1: Float = 0
    var pineLP2: Float = 0
    var whistleBP1: Float = 0
    var whistleBP2: Float = 0
    var slipLP: Float = 0
    var smoothGain: Float = 0
    var smoothCutoff: Float = 0.05
    var smoothSlip: Float = 0
}

private struct WildlifeDSP {
    var rng: UInt32 = 0x51A7_C3E1
    // Daytime bird voice (2-harmonic FM syrinx)
    var birdTimer: Float = 1.2
    var birdDur: Float = 0
    var birdAge: Float = 1.0
    var birdBaseFreq: Float = 2600
    var birdSlope: Float = 0.22
    var birdNotes: Float = 3.0
    var birdPhase: Float = 0
    var birdIsHawk: Bool = false
    // Nighttime alpine owl voice (two-note resonant hoot)
    var owlTimer: Float = 3.5
    var owlAge: Float = 10.0
    var owlPhase: Float = 0
    var owlBreathLP: Float = 0
    // Close-range wingbeat air whoosh when bird is flapping nearby
    var wingPhase: Float = 0
    var wingLP: Float = 0
    var wingEnv: Float = 0
}

private struct DeerDSP {
    var rng: UInt32 = 0x3D91_A4F7
    var t: Float = 0
    var rustleLP: Float = 0
    var rustleEnv: Float = 0
    var grazeTimer: Float = 1.4
    var grazeEnv: Float = 0
}

private struct MeadowDSP {
    var rng: UInt32 = 0xA5C3_917D
    var t: Float = 0
    // Crickets (3 slightly detuned organic oscillators)
    var cPhase1: Float = 0
    var cPhase2: Float = 0
    var cPhase3: Float = 0
    // Ground footsteps
    var stepAccum: Float = 0
    var stepEnv: Float = 0
    var stepLP: Float = 0
    var stepHP: Float = 0
    var smoothNight: Float = 0
}

@inline(__always)
private func fastWhite(_ rng: inout UInt32) -> Float {
    var x = rng
    x ^= x &<< 13
    x ^= x &>> 17
    x ^= x &<< 5
    rng = x
    return Float(x & 0xFFFF) * (1.0 / 32767.5) - 1.0
}

@inline(__always)
private func fastPink(_ white: Float, _ p0: inout Float, _ p1: inout Float, _ p2: inout Float) -> Float {
    p0 = 0.9965 * p0 + white * 0.029
    p1 = 0.9840 * p1 + white * 0.033
    p2 = 0.9480 * p2 + white * 0.049
    return p0 + p1 + p2 + white * 0.017
}

/// Lock-free, zero-asset 3D Binaural HRTF Spatial Audio engine built on Apple's
/// `AVAudioEnvironmentNode` + optional AirPods `CMHeadphoneMotionManager` head tracking.
///
/// Efficiency profile:
/// - **Disk size**: 0 bytes of bundled audio files (100% procedural physical DSP)
/// - **Memory**: ~0 KB decoded audio buffers (inline DSP states only)
/// - **Speed**: 4 mono `AVAudioSourceNode`s with non-blocking lock-free snapshots & silence gating
/// - **Quality**: Native Apple `.HRTFHQ` 3D binaural spatialization, valley canyon reverb,
///   3D bird Doppler shift, distance air-absorption, and live AirPods head tracking.
final class AmbientAudioEngine {
    private let engine = AVAudioEngine()
    private let environment = AVAudioEnvironmentNode()

    private var riverNode: AVAudioSourceNode?
    private var windNode: AVAudioSourceNode?
    private var wildlifeNode: AVAudioSourceNode?
    private var deerNode: AVAudioSourceNode?
    private var meadowNode: AVAudioSourceNode?

    // Pre-allocated C-style lock & DSP states (no Swift ARC or heap allocs on audio thread)
    private let unfairLock = UnsafeMutablePointer<os_unfair_lock>.allocate(capacity: 1)
    private let sharedSnapshot = UnsafeMutablePointer<SpatialAudioSnapshot>.allocate(capacity: 1)
    private let riverState = UnsafeMutablePointer<RiverDSP>.allocate(capacity: 1)
    private let windState = UnsafeMutablePointer<WindDSP>.allocate(capacity: 1)
    private let wildlifeState = UnsafeMutablePointer<WildlifeDSP>.allocate(capacity: 1)
    private let deerState = UnsafeMutablePointer<DeerDSP>.allocate(capacity: 1)
    private let meadowState = UnsafeMutablePointer<MeadowDSP>.allocate(capacity: 1)

    // Live AirPods / spatial headphones head tracking
    private let headphoneMotion = CMHeadphoneMotionManager()
    private let headLock = UnsafeMutablePointer<os_unfair_lock>.allocate(capacity: 1)
    private var headRot = CMRotationMatrix(
        m11: 1, m12: 0, m13: 0,
        m21: 0, m22: 1, m23: 0,
        m31: 0, m32: 0, m33: 1
    )
    private var headTrackingLive: Bool = false
    private var headTrackingEnabled: Bool = true
    var onHeadTrackingChanged: ((Bool) -> Void)?

    private var isStarted: Bool = false
    private var observers: [NSObjectProtocol] = []

    init() {
        unfairLock.initialize(to: os_unfair_lock())
        sharedSnapshot.initialize(to: SpatialAudioSnapshot())
        riverState.initialize(to: RiverDSP())
        windState.initialize(to: WindDSP())
        wildlifeState.initialize(to: WildlifeDSP())
        deerState.initialize(to: DeerDSP())
        meadowState.initialize(to: MeadowDSP())
        headLock.initialize(to: os_unfair_lock())
    }

    deinit {
        stop()
        unfairLock.deinitialize(count: 1)
        unfairLock.deallocate()
        sharedSnapshot.deinitialize(count: 1)
        sharedSnapshot.deallocate()
        riverState.deinitialize(count: 1)
        riverState.deallocate()
        windState.deinitialize(count: 1)
        windState.deallocate()
        wildlifeState.deinitialize(count: 1)
        wildlifeState.deallocate()
        deerState.deinitialize(count: 1)
        deerState.deallocate()
        meadowState.deinitialize(count: 1)
        meadowState.deallocate()
        headLock.deinitialize(count: 1)
        headLock.deallocate()
    }

    func start() {
        guard !isStarted else { return }

        configureAudioSession()
        configureEnvironmentNode()

        // Native 48 kHz mono format: half the DSP work of stereo; AVAudioEnvironmentNode
        // performs all 3D binaural HRTF rendering, elevation, and reverb in hardware DSP.
        let sampleRate = AVAudioSession.sharedInstance().sampleRate > 0
            ? AVAudioSession.sharedInstance().sampleRate
            : 48_000.0
        guard let monoFormat = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1) else {
            return
        }
        let sr = Float(sampleRate)
        let invSr = 1.0 / sr

        let lockPtr = unfairLock
        let snapPtr = sharedSnapshot

        // 1. Alpine River Rapids 3D Emitter
        let rState = riverState
        var rCached = SpatialAudioSnapshot()
        let rNode = AVAudioSourceNode(format: monoFormat) { isSilence, _, frameCount, audioBufferList -> OSStatus in
            let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
            guard let out = abl[0].mData?.assumingMemoryBound(to: Float.self) else { return noErr }
            if os_unfair_lock_trylock(lockPtr) {
                rCached = snapPtr.pointee
                os_unfair_lock_unlock(lockPtr)
            }
            let n = Int(frameCount)
            if rCached.muted {
                isSilence.pointee = true
                memset(out, 0, n * MemoryLayout<Float>.size)
                return noErr
            }
            // Distance-dependent air absorption + analytical terrain hill occlusion:
            // close unobstructed boulders = sparkling highs; behind a ridge = warm muffled roar
            let distNorm = min(rCached.riverDist / 45.0, 1.0)
            let occ = max(0.0, min(1.0, rCached.riverOcclusion))
            let targetGain: Float = 0.42 * (1.0 - occ * 0.45)
            let targetCutoff: Float = max(0.035, (0.34 - distNorm * 0.24) * (1.0 - occ * 0.72))
            let sparkleMix: Float = 0.42 * (1.0 - distNorm * 0.72) * (1.0 - occ * 0.85)

            var st = rState.pointee
            for i in 0..<n {
                st.smoothGain += 0.0008 * (targetGain - st.smoothGain)
                st.smoothCutoff += 0.0008 * (targetCutoff - st.smoothCutoff)
                let w = fastWhite(&st.rng)
                let pink = fastPink(w, &st.p0, &st.p1, &st.p2)

                // Deep alpine water rush + slow organic turbulence swell
                st.lfoPhase += invSr * 2.15
                if st.lfoPhase > 6.2831853 { st.lfoPhase -= 6.2831853 }
                let swell = 0.82 + 0.18 * sinf(st.lfoPhase)
                st.bedLP += 0.11 * (pink - st.bedLP)

                // Two-pole resonant bubble/splash droplet bursts (~1.6 kHz & ~2.9 kHz)
                let excite = (st.rng & 0x3FF) == 0 ? w * 2.4 : w * 0.06
                let b1 = 0.16 * excite + 1.62 * st.b1y1 - 0.88 * st.b1y2
                st.b1y2 = st.b1y1
                st.b1y1 = b1
                let b2 = 0.12 * w * 0.14 + 1.32 * st.b2y1 - 0.84 * st.b2y2
                st.b2y2 = st.b2y1
                st.b2y1 = b2

                let raw = (st.bedLP * 1.35 + (b1 + b2) * sparkleMix) * swell
                st.airLP += st.smoothCutoff * (raw - st.airLP)
                out[i] = max(-0.9, min(0.9, st.airLP * st.smoothGain))
            }
            rState.pointee = st
            return noErr
        }

        // 2. Pine Canopy Wind & High-Altitude Flight Slipstream Emitter
        let wState = windState
        var wCached = SpatialAudioSnapshot()
        let wNode = AVAudioSourceNode(format: monoFormat) { isSilence, _, frameCount, audioBufferList -> OSStatus in
            let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
            guard let out = abl[0].mData?.assumingMemoryBound(to: Float.self) else { return noErr }
            if os_unfair_lock_trylock(lockPtr) {
                wCached = snapPtr.pointee
                os_unfair_lock_unlock(lockPtr)
            }
            let n = Int(frameCount)
            if wCached.muted {
                isSilence.pointee = true
                memset(out, 0, n * MemoryLayout<Float>.size)
                return noErr
            }
            let altLift = min(wCached.altitude / 32.0, 1.0)
            let slipTarget = wCached.flying ? min(wCached.moveSpeed / 14.0, 1.0) * 0.22 : 0.0
            let gainTarget = 0.08 + wCached.windGust * 0.18 + altLift * 0.16
            let cutTarget = 0.025 + wCached.windGust * 0.065 + altLift * 0.06

            var st = wState.pointee
            for i in 0..<n {
                st.smoothGain += 0.0005 * (gainTarget - st.smoothGain)
                st.smoothCutoff += 0.0005 * (cutTarget - st.smoothCutoff)
                st.smoothSlip += 0.0008 * (slipTarget - st.smoothSlip)

                let w = fastWhite(&st.rng)
                let pink = fastPink(w, &st.p0, &st.p1, &st.p2)

                // Pine-needle bandpass sigh
                st.pineLP1 += st.smoothCutoff * (pink - st.pineLP1)
                st.pineLP2 += (st.smoothCutoff * 0.55) * (st.pineLP1 - st.pineLP2)
                let pine = (st.pineLP1 - st.pineLP2 * 0.62) * 3.4

                // Soft airy upper-canopy whistle resonance
                st.whistleBP1 += 0.095 * ((pink - st.pineLP1) - st.whistleBP1)
                st.whistleBP2 += 0.045 * (st.whistleBP1 - st.whistleBP2)
                let whistle = (st.whistleBP1 - st.whistleBP2) * 1.15

                // Smooth flight air slipstream
                st.slipLP += 0.16 * (pink - st.slipLP)
                let sig = (pine + whistle) * st.smoothGain + st.slipLP * st.smoothSlip
                out[i] = max(-0.85, min(0.85, sig))
            }
            wState.pointee = st
            return noErr
        }

        // 3. 3D Soaring Canyon Birds (Day) & Barred Alpine Owl (Night) Emitter
        let bState = wildlifeState
        var bCached = SpatialAudioSnapshot()
        let bNode = AVAudioSourceNode(format: monoFormat) { isSilence, _, frameCount, audioBufferList -> OSStatus in
            let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
            guard let out = abl[0].mData?.assumingMemoryBound(to: Float.self) else { return noErr }
            if os_unfair_lock_trylock(lockPtr) {
                bCached = snapPtr.pointee
                os_unfair_lock_unlock(lockPtr)
            }
            let n = Int(frameCount)
            if bCached.muted {
                isSilence.pointee = true
                memset(out, 0, n * MemoryLayout<Float>.size)
                return noErr
            }

            var st = bState.pointee
            let blockSec = Float(n) * invSr
            let day = bCached.dayFactor
            let night = bCached.nightFactor

            // Fast silence gate when no voice or wingbeat is active and timers aren't about to trigger
            let wantWing = bCached.birdFlapping && bCached.birdDist < 22.0
            let birdIdle = day <= 0.12 || (st.birdAge >= st.birdDur && st.birdTimer > blockSec)
            let owlIdle = night <= 0.18 || (st.owlAge >= 1.45 && st.owlTimer > blockSec)
            if birdIdle && owlIdle && !wantWing && st.wingEnv < 0.001 {
                if day > 0.12 { st.birdTimer -= blockSec }
                if night > 0.18 { st.owlTimer -= blockSec }
                bState.pointee = st
                isSilence.pointee = true
                memset(out, 0, n * MemoryLayout<Float>.size)
                return noErr
            }

            let doppler = bCached.birdDoppler
            let wingProx = max(0.0, 1.0 - bCached.birdDist / 22.0)
            let wingRate: Float = bCached.birdIsSongbird ? 5.6 : 2.6
            for i in 0..<n {
                var sig: Float = 0.0

                // Subtle close-range wingbeat air whoosh when a bird flaps nearby
                let targetWing: Float = wantWing ? wingProx * 0.065 : 0.0
                st.wingEnv += 0.0012 * (targetWing - st.wingEnv)
                if st.wingEnv > 0.0006 {
                    st.wingPhase += 6.2831853 * wingRate * invSr
                    if st.wingPhase > 628.3185 { st.wingPhase -= 628.3185 }
                    let pulse = max(0.0, sinf(st.wingPhase))
                    let w = fastWhite(&st.rng)
                    st.wingLP += 0.09 * (w - st.wingLP)
                    sig += st.wingLP * pulse * pulse * st.wingEnv
                }

                // Daytime alpine songbird / canyon hawk calls positioned at real 3D bird_pos
                if day > 0.12 {
                    st.birdTimer -= invSr
                    if st.birdTimer <= 0 && st.birdAge >= st.birdDur {
                        let _ = fastWhite(&st.rng)
                        let r = st.rng
                        st.birdAge = 0
                        st.birdIsHawk = !bCached.birdIsSongbird && (r & 0x3) == 0
                        if st.birdIsHawk {
                            st.birdDur = 0.58 + Float(r & 0xFF) / 255.0 * 0.28
                            st.birdBaseFreq = 1650 + Float((r >> 8) & 0xFF) / 255.0 * 420
                            st.birdSlope = -0.34
                            st.birdNotes = 1.0
                            st.birdTimer = 4.2 + Float((r >> 16) & 0xFF) / 255.0 * 5.0
                        } else {
                            st.birdDur = 0.24 + Float(r & 0xFF) / 255.0 * 0.28
                            st.birdBaseFreq = 2350 + Float((r >> 8) & 0xFF) / 255.0 * 1450
                            st.birdSlope = 0.18 + Float((r >> 12) & 0x3F) / 63.0 * 0.18
                            st.birdNotes = Float(2 + Int((r >> 20) & 0x3))
                            st.birdTimer = 1.4 + Float((r >> 16) & 0xFF) / 255.0 * 3.2
                        }
                    }
                    if st.birdAge < st.birdDur {
                        let u = st.birdAge / max(st.birdDur, 0.01)
                        let env: Float
                        let freq: Float
                        if st.birdIsHawk {
                            // Gliding alpine hawk downward cry with slight rasp
                            let attack = min(u * 9.0, 1.0)
                            let release = powf(max(0.0, 1.0 - u), 1.4)
                            env = attack * release
                            freq = st.birdBaseFreq * (1.0 + st.birdSlope * u) * doppler
                        } else {
                            // Crisp multi-syllable mountain songbird trill
                            let arch = sinf(u * .pi)
                            let syllable = 0.45 + 0.55 * sinf(u * .pi * st.birdNotes * 2.0)
                            env = arch * arch * max(0.0, syllable)
                            freq = st.birdBaseFreq * (1.0 + st.birdSlope * sinf(u * .pi * st.birdNotes)) * doppler
                        }
                        st.birdPhase += 6.2831853 * freq * invSr
                        if st.birdPhase > 628.3185 { st.birdPhase -= 628.3185 }
                        // Fundamental + soft 2nd harmonic syrinx timbre
                        let tone = sinf(st.birdPhase) * 0.82 + sinf(st.birdPhase * 2.0) * 0.18
                        sig += tone * env * (st.birdIsHawk ? 0.16 : 0.13) * day
                        st.birdAge += invSr
                    }
                }

                // Nighttime resonant two-note alpine barred-owl hoot
                if night > 0.18 {
                    st.owlTimer -= invSr
                    if st.owlTimer <= 0 && st.owlAge >= 1.45 {
                        let _ = fastWhite(&st.rng)
                        st.owlAge = 0
                        st.owlTimer = 8.0 + Float(st.rng & 0xFF) / 255.0 * 10.0
                    }
                    if st.owlAge < 1.42 {
                        let env1: Float = st.owlAge < 0.30 ? sinf((st.owlAge / 0.30) * .pi) : 0.0
                        let env2: Float = (st.owlAge > 0.48 && st.owlAge < 1.38)
                            ? sinf(((st.owlAge - 0.48) / 0.90) * .pi)
                            : 0.0
                        let env = env1 * 0.72 + env2
                        let baseFreq: Float = st.owlAge < 0.40 ? 432.0 : 382.0 - max(0, st.owlAge - 0.9) * 32.0
                        let vib = 1.0 + 0.012 * sinf(st.owlAge * 26.0)
                        st.owlPhase += 6.2831853 * baseFreq * vib * invSr
                        if st.owlPhase > 628.3185 { st.owlPhase -= 628.3185 }
                        // Pure hollow woodwind fundamental + delicate breath air
                        let breath = fastWhite(&st.rng)
                        st.owlBreathLP += 0.06 * (breath - st.owlBreathLP)
                        let hoot = (sinf(st.owlPhase) * 0.92 + sinf(st.owlPhase * 2.0) * 0.05 + st.owlBreathLP * 0.08)
                        sig += hoot * env * 0.14 * night
                        st.owlAge += invSr
                    }
                }

                out[i] = max(-0.85, min(0.85, sig))
            }
            bState.pointee = st
            return noErr
        }

        // 4. Dedicated 3D Living Deer Emitter (anchored independently at live deer_pos)
        let dState = deerState
        var dCached = SpatialAudioSnapshot()
        let dNode = AVAudioSourceNode(format: monoFormat) { isSilence, _, frameCount, audioBufferList -> OSStatus in
            let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
            guard let out = abl[0].mData?.assumingMemoryBound(to: Float.self) else { return noErr }
            if os_unfair_lock_trylock(lockPtr) {
                dCached = snapPtr.pointee
                os_unfair_lock_unlock(lockPtr)
            }
            let n = Int(frameCount)
            let walking = (dCached.deerState == 2 || dCached.deerWalking) && dCached.deerDist < 18.0
            let grazing = dCached.deerState == 0 && dCached.deerDist < 12.0
            if dCached.muted || (!walking && !grazing && dState.pointee.rustleEnv < 0.001 && dState.pointee.grazeEnv < 0.001) {
                isSilence.pointee = true
                memset(out, 0, n * MemoryLayout<Float>.size)
                return noErr
            }
            var st = dState.pointee
            let walkProx = max(0.0, 1.0 - dCached.deerDist / 18.0)
            let grazeProx = max(0.0, 1.0 - dCached.deerDist / 12.0)
            for i in 0..<n {
                st.t += invSr
                var sig: Float = 0.0
                let w = fastWhite(&st.rng)
                st.rustleLP += 0.14 * (w - st.rustleLP)
                let hp = w - st.rustleLP

                // Soft mossy grass brush + rhythmic hoof cadence when deer strolls through meadow
                let targetRustle: Float = walking ? walkProx * 0.095 : 0.0
                st.rustleEnv += 0.0015 * (targetRustle - st.rustleEnv)
                if st.rustleEnv > 0.0006 {
                    let stride = 0.45 + 0.55 * max(0.0, sinf(st.t * 8.2))
                    sig += hp * st.rustleEnv * stride
                }

                // Delicate intermittent meadow-grass nibble when standing near a grazing deer
                if grazing {
                    st.grazeTimer -= invSr
                    if st.grazeTimer <= 0 {
                        st.grazeEnv = grazeProx * 0.055
                        st.grazeTimer = 0.9 + Float(st.rng & 0xFF) / 255.0 * 1.9
                    }
                }
                if st.grazeEnv > 0.0006 {
                    sig += hp * st.grazeEnv
                    st.grazeEnv *= 0.9991
                }
                out[i] = max(-0.85, min(0.85, sig))
            }
            dState.pointee = st
            return noErr
        }

        // 5. Meadow Life (Night Crickets & Soft Ground Footsteps) Emitter
        let mState = meadowState
        var mCached = SpatialAudioSnapshot()
        let mNode = AVAudioSourceNode(format: monoFormat) { isSilence, _, frameCount, audioBufferList -> OSStatus in
            let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
            guard let out = abl[0].mData?.assumingMemoryBound(to: Float.self) else { return noErr }
            if os_unfair_lock_trylock(lockPtr) {
                mCached = snapPtr.pointee
                os_unfair_lock_unlock(lockPtr)
            }
            let n = Int(frameCount)
            let wantCrickets = mCached.nightFactor > 0.12
            let wantSteps = !mCached.flying && mCached.moveSpeed > 0.35
            if mCached.muted || (!wantCrickets && !wantSteps && mState.pointee.stepEnv < 0.001 && mState.pointee.smoothNight < 0.005) {
                isSilence.pointee = true
                memset(out, 0, n * MemoryLayout<Float>.size)
                return noErr
            }

            var st = mState.pointee
            let stepRate = min(mCached.moveSpeed * 0.56, 2.6) // steps per second

            for i in 0..<n {
                st.t += invSr
                st.smoothNight += 0.0006 * (mCached.nightFactor - st.smoothNight)
                var sig: Float = 0.0

                // Multi-voice natural night crickets (3 subtly detuned pulse trains)
                if st.smoothNight > 0.01 {
                    let p1 = max(0.0, sinf(st.t * 19.5)) * max(0.0, sinf(st.t * 224.0))
                    let p2 = max(0.0, sinf(st.t * 16.2 + 1.9)) * max(0.0, sinf(st.t * 208.0))
                    let p3 = max(0.0, sinf(st.t * 22.1 + 3.7)) * max(0.0, sinf(st.t * 240.0))
                    st.cPhase1 += 6.2831853 * 4280.0 * invSr
                    st.cPhase2 += 6.2831853 * 4490.0 * invSr
                    st.cPhase3 += 6.2831853 * 4050.0 * invSr
                    if st.cPhase1 > 628.3185 { st.cPhase1 -= 628.3185 }
                    if st.cPhase2 > 628.3185 { st.cPhase2 -= 628.3185 }
                    if st.cPhase3 > 628.3185 { st.cPhase3 -= 628.3185 }
                    let cr = (sinf(st.cPhase1) * p1 + sinf(st.cPhase2) * p2 * 0.72 + sinf(st.cPhase3) * p3 * 0.55)
                    sig += cr * 0.022 * st.smoothNight
                }

                // Subtle soft pine-needle/moss footsteps while walking
                if wantSteps {
                    st.stepAccum += stepRate * invSr
                    if st.stepAccum >= 1.0 {
                        st.stepAccum -= 1.0
                        st.stepEnv = min(0.11, 0.045 + mCached.moveSpeed * 0.015)
                    }
                }
                if st.stepEnv > 0.0008 {
                    let w = fastWhite(&st.rng)
                    st.stepLP += 0.18 * (w - st.stepLP)
                    st.stepHP += 0.03 * (st.stepLP - st.stepHP)
                    sig += (st.stepLP - st.stepHP) * st.stepEnv * 1.4
                    st.stepEnv *= 0.99935 // ~75 ms soft mossy footfall decay
                }

                out[i] = max(-0.85, min(0.85, sig))
            }
            mState.pointee = st
            return noErr
        }

        // Configure per-emitter 3D Spatial Audio rendering & canyon reverb blend
        let algo = preferredMixingAlgorithm()
        configureEmitter(rNode, algorithm: algo, reverbBlend: 0.09, occlusion: 0.0)
        configureEmitter(wNode, algorithm: algo, reverbBlend: 0.04, occlusion: 0.0)
        configureEmitter(bNode, algorithm: algo, reverbBlend: 0.26, occlusion: 0.0)
        configureEmitter(dNode, algorithm: algo, reverbBlend: 0.08, occlusion: 0.0)
        configureEmitter(mNode, algorithm: algo, reverbBlend: 0.10, occlusion: 0.0)

        // Attach & connect all 5 mono 3D emitters -> AVAudioEnvironmentNode -> mainMixerNode
        engine.attach(environment)
        engine.attach(rNode)
        engine.attach(wNode)
        engine.attach(bNode)
        engine.attach(dNode)
        engine.attach(mNode)

        engine.connect(rNode, to: environment, format: monoFormat)
        engine.connect(wNode, to: environment, format: monoFormat)
        engine.connect(bNode, to: environment, format: monoFormat)
        engine.connect(dNode, to: environment, format: monoFormat)
        engine.connect(mNode, to: environment, format: monoFormat)
        engine.connect(environment, to: engine.mainMixerNode, format: nil)

        engine.mainMixerNode.outputVolume = 0.92
        engine.prepare()

        do {
            try engine.start()
            riverNode = rNode
            windNode = wNode
            wildlifeNode = bNode
            deerNode = dNode
            meadowNode = mNode
            isStarted = true
            startHeadphoneMotionIfAvailable()
            installLifecycleObservers()
        } catch {
            // Non-fatal in headless simulator or test environments without audio hardware
        }
    }

    private func configureAudioSession() {
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.ambient, mode: .default, options: [.mixWithOthers])
            try session.setPreferredSampleRate(48_000)
            try session.setPreferredIOBufferDuration(0.0106) // ~512 frames @ 48 kHz
            if #available(iOS 15.0, *) {
                try? session.setSupportsMultichannelContent(true)
            }
            try session.setActive(true)
        } catch {
            // Audio session failure is non-fatal
        }
    }

    private func configureEnvironmentNode() {
        environment.outputType = .auto
        environment.distanceAttenuationParameters.distanceAttenuationModel = .inverse
        environment.distanceAttenuationParameters.referenceDistance = 3.0
        environment.distanceAttenuationParameters.rolloffFactor = 0.72
        environment.distanceAttenuationParameters.maximumDistance = 120.0

        // Gentle open-canyon acoustic reverb for birds, owls, and valley depth
        environment.reverbParameters.enable = true
        environment.reverbParameters.loadFactoryReverbPreset(.largeHall2)
        environment.reverbParameters.level = -15.0
    }

    private func preferredMixingAlgorithm() -> AVAudio3DMixingRenderingAlgorithm {
        // `.auto` engages Apple Spatial Audio / Personalized HRTF on AirPods & headphones
        // and clean binaural/stereo downmix on built-in iPhone speakers.
        if #available(iOS 15.0, *) {
            return .auto
        }
        return .HRTFHQ
    }

    private func configureEmitter(
        _ node: AVAudioSourceNode,
        algorithm: AVAudio3DMixingRenderingAlgorithm,
        reverbBlend: Float,
        occlusion: Float
    ) {
        node.renderingAlgorithm = algorithm
        node.sourceMode = .spatializeIfMono
        node.pointSourceInHeadMode = .mono
        node.reverbBlend = reverbBlend
        node.occlusion = occlusion
    }

    private func startHeadphoneMotionIfAvailable() {
        guard headphoneMotion.isDeviceMotionAvailable else { return }
        let hLock = headLock
        headphoneMotion.startDeviceMotionUpdates(to: OperationQueue()) { [weak self] motion, _ in
            guard let self, let motion else { return }
            let m = motion.attitude.rotationMatrix
            os_unfair_lock_lock(hLock)
            self.headRot = m
            let changed = !self.headTrackingLive
            self.headTrackingLive = true
            let active = self.headTrackingEnabled
            os_unfair_lock_unlock(hLock)
            if changed {
                DispatchQueue.main.async {
                    self.onHeadTrackingChanged?(active)
                }
            }
        }
    }

    private func installLifecycleObservers() {
        let nc = NotificationCenter.default
        let inter = nc.addObserver(
            forName: AVAudioSession.interruptionNotification,
            object: nil,
            queue: .main
        ) { [weak self] note in
            guard let self,
                  let info = note.userInfo,
                  let raw = info[AVAudioSessionInterruptionTypeKey] as? UInt,
                  let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }
            if type == .ended {
                try? AVAudioSession.sharedInstance().setActive(true)
                try? self.engine.start()
            }
        }
        let route = nc.addObserver(
            forName: AVAudioSession.routeChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            guard let self else { return }
            let hasHeadphones = AVAudioSession.sharedInstance().currentRoute.outputs.contains {
                $0.portType == .bluetoothA2DP
                    || $0.portType == .bluetoothHFP
                    || $0.portType == .headphones
                    || $0.portType == .usbAudio
            }
            if !hasHeadphones {
                os_unfair_lock_lock(self.headLock)
                let wasLive = self.headTrackingLive
                self.headTrackingLive = false
                os_unfair_lock_unlock(self.headLock)
                if wasLive {
                    self.onHeadTrackingChanged?(false)
                }
            }
        }
        observers = [inter, route]
    }

    /// Updates 3D listener pose, all 4 spatial emitter coordinates, and lock-free DSP telemetry.
    func update(telemetry t: ValleyFrameTelemetry) {
        let cx = t.cam_pos.0, cy = t.cam_pos.1, cz = t.cam_pos.2
        let fx = t.cam_forward.0, fy = t.cam_forward.1, fz = t.cam_forward.2
        let ux = t.cam_up.0, uy = t.cam_up.1, uz = t.cam_up.2

        // Compose optional AirPods head-tracking attitude into the 3D world listener orientation
        var outFwd = AVAudio3DVector(x: fx, y: fy, z: fz)
        var outUp = AVAudio3DVector(x: ux, y: uy, z: uz)

        os_unfair_lock_lock(headLock)
        let useHead = headTrackingLive && headTrackingEnabled
        let m = headRot
        os_unfair_lock_unlock(headLock)

        if useHead {
            // World camera basis: right = forward x up, back = -forward
            let rx = fy * uz - fz * uy
            let ry = fz * ux - fx * uz
            let rz = fx * uy - fy * ux
            // Local head forward (0, 0, -1) and up (0, 1, 0) rotated by AirPods attitude
            let lfx = Float(-m.m13), lfy = Float(-m.m23), lfz = Float(-m.m33)
            let lux = Float(m.m12), luy = Float(m.m22), luz = Float(m.m32)
            outFwd = AVAudio3DVector(
                x: rx * lfx + ux * lfy - fx * lfz,
                y: ry * lfx + uy * lfy - fy * lfz,
                z: rz * lfx + uz * lfy - fz * lfz
            )
            outUp = AVAudio3DVector(
                x: rx * lux + ux * luy - fx * luz,
                y: ry * lux + uy * luy - fy * luz,
                z: rz * lux + uz * luy - fz * luz
            )
        }

        if isStarted {
            environment.listenerPosition = AVAudio3DPoint(x: cx, y: cy, z: cz)
            environment.listenerVectorOrientation = AVAudio3DVectorOrientation(
                forward: outFwd,
                up: outUp
            )

            // 1. River rapids anchored to exact nearest river surface point with physical hill occlusion
            riverNode?.position = AVAudio3DPoint(
                x: t.river_pos.0,
                y: t.river_pos.1,
                z: t.river_pos.2
            )
            riverNode?.occlusion = -max(0.0, min(1.0, t.river_occlusion)) * 18.0

            // 2. Wind anchored upwind in the pine canopy relative to listener
            windNode?.position = AVAudio3DPoint(
                x: cx + t.wind_dir.0 * 7.5,
                y: cy + 2.8,
                z: cz + t.wind_dir.1 * 7.5
            )

            // 3. Birds anchored to live 3D soaring bird coordinates (overhead & sweeping!)
            wildlifeNode?.position = AVAudio3DPoint(
                x: t.bird_pos.0,
                y: t.bird_pos.1,
                z: t.bird_pos.2
            )

            // 4. Living deer anchored independently at live 3D deer world position
            deerNode?.position = AVAudio3DPoint(
                x: t.deer_pos.0,
                y: t.deer_pos.1,
                z: t.deer_pos.2
            )

            // 5. Meadow footsteps directly underfoot when walking, or nearby grass bed for crickets
            if !t.flying && t.move_speed > 0.35 {
                meadowNode?.position = AVAudio3DPoint(x: cx, y: cy - 1.5, z: cz)
            } else {
                meadowNode?.position = AVAudio3DPoint(
                    x: cx + t.cam_forward.0 * 4.5,
                    y: cy - 1.2,
                    z: cz + t.cam_forward.2 * 4.5
                )
            }
        }

        // Compute radial bird Doppler shift: f' = f / (1 - v_approach / c_sound)
        let bdx = t.bird_pos.0 - cx
        let bdy = t.bird_pos.1 - cy
        let bdz = t.bird_pos.2 - cz
        let bDist = max(sqrtf(bdx * bdx + bdy * bdy + bdz * bdz), 0.5)
        let vRadial = (bdx * t.bird_vel.0 + bdy * t.bird_vel.1 + bdz * t.bird_vel.2) / bDist
        let doppler = max(0.88, min(1.14, 343.0 / max(280.0, 343.0 + vRadial)))

        let ddx = t.deer_pos.0 - cx
        let ddy = t.deer_pos.1 - cy
        let ddz = t.deer_pos.2 - cz
        let dDist = sqrtf(ddx * ddx + ddy * ddy + ddz * ddz)

        os_unfair_lock_lock(unfairLock)
        sharedSnapshot.pointee.riverDist = t.river_dist_m
        sharedSnapshot.pointee.riverOcclusion = t.river_occlusion
        sharedSnapshot.pointee.windGust = t.wind_gust
        sharedSnapshot.pointee.altitude = t.altitude_m
        sharedSnapshot.pointee.dayFactor = t.day_factor
        sharedSnapshot.pointee.nightFactor = t.night_factor
        sharedSnapshot.pointee.moveSpeed = t.move_speed
        sharedSnapshot.pointee.birdDoppler = doppler
        sharedSnapshot.pointee.birdDist = bDist
        sharedSnapshot.pointee.deerDist = dDist
        sharedSnapshot.pointee.flying = t.flying
        sharedSnapshot.pointee.birdIsSongbird = t.bird_is_songbird
        sharedSnapshot.pointee.birdFlapping = t.bird_flapping
        sharedSnapshot.pointee.deerWalking = t.deer_walking
        sharedSnapshot.pointee.deerState = t.deer_state
        os_unfair_lock_unlock(unfairLock)
    }

    func setMuted(_ isMuted: Bool) {
        os_unfair_lock_lock(unfairLock)
        sharedSnapshot.pointee.muted = isMuted
        os_unfair_lock_unlock(unfairLock)
    }

    func setHeadTrackingEnabled(_ enabled: Bool) {
        os_unfair_lock_lock(headLock)
        headTrackingEnabled = enabled
        let active = enabled && headTrackingLive
        os_unfair_lock_unlock(headLock)
        DispatchQueue.main.async { [weak self] in
            self?.onHeadTrackingChanged?(active)
        }
    }

    func stop() {
        guard isStarted else { return }
        isStarted = false
        for obs in observers {
            NotificationCenter.default.removeObserver(obs)
        }
        observers.removeAll()
        headphoneMotion.stopDeviceMotionUpdates()
        engine.stop()
        for node in [riverNode, windNode, wildlifeNode, deerNode, meadowNode] {
            if let n = node {
                engine.detach(n)
            }
        }
        engine.detach(environment)
        riverNode = nil
        windNode = nil
        wildlifeNode = nil
        deerNode = nil
        meadowNode = nil
    }
}

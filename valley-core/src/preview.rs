//! High-resolution preview & 4K upscaling comparison generator for `valley-core`.
//! Default mode: renders 2560x1440 frames across Dawn, Morning, Sunset, Night, and soaring Aerial Flight.
//! `--compare4k`: renders 3840x2160 Native, Bilinear, and FSR 3.1 + RCAS in the photorealistic valley style!

use exact_gpu_device::Capabilities;
use exact_gpu_wgpu::WgpuDevice;
use std::fs;
use std::path::Path;
use valley_core::{OutputMode, UpscaleMode, ValleyEngine};

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn write_ppm(path: &str, w: u32, h: u32, rgba: &[u8]) {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.reserve((w * h * 3) as usize);
    for px in rgba.chunks_exact(4) {
        out.push(px[0]);
        out.push(px[1]);
        out.push(px[2]);
    }
    fs::write(path, out).expect("write ppm");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let vpak_path = std::env::var("VALLEY_VPAK")
        .unwrap_or_else(|_| "ValleyApp/Resources/valley.vpak".to_string());
    let ibl_path = std::env::var("VALLEY_IBL")
        .unwrap_or_else(|_| "ValleyApp/Resources/valley.ibl".to_string());
    let vpak = Path::new(&vpak_path);
    let ibl = Path::new(&ibl_path);

    if args.iter().any(|a| a == "--edr") {
        let size = [786u32, 1704u32];
        let headroom = 4.0_f32;
        let gpu = pollster::block_on(WgpuDevice::new(Capabilities::TEXTURE_COMPRESSION_ASTC))
            .expect("headless gpu");
        let mut engine = ValleyEngine::new_with_options(
            vpak,
            ibl,
            size,
            gpu,
            false,
            UpscaleMode::Fsr3,
            OutputMode::Edr { headroom },
        )
        .expect("ValleyEngine::new_with_options(EDR)");
        engine.state.time_paused = true;
        engine.state.hour = 9.4;
        while !engine.streaming_complete() {
            let _ = engine.render_step(1.0 / 60.0, false);
        }
        for _ in 0..8 {
            let _ = engine.render_step(1.0 / 60.0, false);
        }
        let (telem, bytes) = engine.render_step(1.0 / 60.0, true);
        let raw = bytes.expect("EDR float16 readback");
        let mut max_rgb = 0.0_f32;
        let mut above_sdr = 0usize;
        let mut nan_count = 0usize;
        let mut total_px = 0usize;
        for px in raw.chunks_exact(8) {
            total_px += 1;
            let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
            let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
            let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
            if !r.is_finite() || !g.is_finite() || !b.is_finite() {
                nan_count += 1;
                continue;
            }
            let peak = r.max(g).max(b);
            if peak > max_rgb {
                max_rgb = peak;
            }
            if peak > 1.01 {
                above_sdr += 1;
            }
        }
        println!(
            "EDR verify ({}x{}, headroom={headroom:.1}x): max_rgb={max_rgb:.3}, hdr_pixels={above_sdr}/{total_px} ({:.1}%), non_finite={nan_count}, smooth_ms={:.2}",
            size[0],
            size[1],
            (above_sdr as f64 / total_px.max(1) as f64) * 100.0,
            telem.frame_ms
        );
        assert_eq!(nan_count, 0, "EDR output must have zero non-finite pixels");
        assert!(
            max_rgb > 1.05 && max_rgb <= headroom + 0.05,
            "EDR peak {max_rgb} should exceed SDR 1.0 and respect headroom {headroom}"
        );
        return;
    }

    if args.iter().any(|a| a == "--profile") {
        let size = [786u32, 1704u32]; // 2x Retina iPhone display (524x1136 FSR3 Quality render)
        let (gpu, has_timestamps) = match pollster::block_on(WgpuDevice::new(
            Capabilities::TEXTURE_COMPRESSION_ASTC | Capabilities::TIMESTAMP_QUERIES,
        )) {
            Ok(gpu) => (gpu, true),
            Err(_) => (
                pollster::block_on(WgpuDevice::new(Capabilities::TEXTURE_COMPRESSION_ASTC))
                    .expect("headless gpu"),
                false,
            ),
        };
        let t0 = std::time::Instant::now();
        let mut engine = ValleyEngine::new(vpak, ibl, size, gpu, false).expect("ValleyEngine::new");
        assert!(
            engine.streaming_complete(),
            "all asset groups must be uploaded before frame 0"
        );
        println!(
            "STARTUP_MS: {:.1} (gpu_timestamps={has_timestamps})",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        engine.state.time_paused = true;
        engine.state.hour = 9.4;
        for f in 0..30 {
            let tf = std::time::Instant::now();
            let (telem, bytes) = engine.render_step(1.0 / 60.0, f >= 25);
            if f == 29 {
                write_ppm("/tmp/iphone_2x.ppm", size[0], size[1], &bytes.unwrap());
            }
            if !(10..25).contains(&f) {
                println!(
                    "frame {:02}: wall={:.2}ms smooth={:.2}ms streamed={} ready={} river_occ={:.2}",
                    f,
                    tf.elapsed().as_secs_f64() * 1000.0,
                    telem.frame_ms,
                    engine.streaming_complete(),
                    telem.ready,
                    telem.river_occlusion
                );
            }
        }
        if has_timestamps {
            let times = engine.drain_pass_times();
            let total_ns: u64 = times.iter().filter_map(|(_, ns)| *ns).sum();
            println!(
                "GPU_PASS_TIMESTAMPS ({} passes, total={:.3}ms):",
                times.len(),
                total_ns as f64 / 1_000_000.0
            );
            for (pass, ns) in times {
                let label = match *pass {
                    898 => "sky_atmo",
                    899 => "water",
                    900 => "cam_mv",
                    901 => "fsr3_prep",
                    902 => "fsr3_accum",
                    903 => "fsr3_rcas",
                    910 => "tonemap",
                    _ => "scene_pass",
                };
                match ns {
                    Some(v) => println!("  pass {:>3} ({label:<10}): {:.3}ms", pass, *v as f64 / 1_000_000.0),
                    None => println!("  pass {:>3} ({label:<10}): unavailable", pass),
                }
            }
        }
        return;
    }

    if args.iter().any(|a| a == "--compare4k") {
        let size = [3840u32, 2160u32];
        let modes = [
            ("native", UpscaleMode::Native, 12u32),
            ("bilinear", UpscaleMode::Bilinear, 12u32),
            ("fsr3", UpscaleMode::Fsr3, 24u32),
        ];
        for (name, mode, settle) in modes {
            let gpu = pollster::block_on(WgpuDevice::new(Capabilities::TEXTURE_COMPRESSION_ASTC)).expect("headless gpu");
            let mut engine = ValleyEngine::new_with_mode(vpak, ibl, size, gpu, false, mode).expect("ValleyEngine");
            engine.state.time_paused = true;
            engine.state.hour = 9.4;
            while !engine.streaming_complete() {
                let _ = engine.render_step(1.0 / 30.0, false);
            }
            for _ in 0..settle {
                let _ = engine.render_step(0.0, false);
            }
            let (telem, bytes) = engine.render_step(0.0, true);
            let path = format!("/tmp/valley_4k_{name}.ppm");
            write_ppm(&path, size[0], size[1], &bytes.unwrap());
            println!("Rendered 4K {name} ({path}): ms={:.1}", telem.frame_ms);
        }
        return;
    }

    let size = [2560u32, 1440u32];
    let gpu = pollster::block_on(WgpuDevice::new(Capabilities::TEXTURE_COMPRESSION_ASTC)).expect("headless gpu");
    let mut engine = ValleyEngine::new(vpak, ibl, size, gpu, false).expect("ValleyEngine::new");
    engine.state.time_paused = true;

    // Stream all GPU assets resident before capturing previews
    while !engine.streaming_complete() {
        let _ = engine.render_step(1.0 / 30.0, false);
    }

    let shots = [
        ("dawn", 5.85_f32),
        ("morning", 9.4_f32),
        ("sunset", 18.25_f32),
        ("night", 23.5_f32),
    ];

    for (name, hour) in shots {
        engine.state.hour = hour;
        for _ in 0..19 {
            let _ = engine.render_step(1.0 / 30.0, false);
        }
        let (telem, bytes) = engine.render_step(1.0 / 30.0, true);
        let path = format!("/tmp/valley_web_{name}.ppm");
        write_ppm(&path, size[0], size[1], &bytes.unwrap());
        println!(
            "Rendered {path}: hour={:.2} ms={:.1} river={:.1}m wind={:.2}",
            telem.hour, telem.frame_ms, telem.river_dist_m, telem.wind_gust
        );
    }

    // TRUE soaring Aerial Fly-mode panorama high above the alpine river valley!
    engine.state.hour = 9.8;
    engine.teleport_eye([-2.5, 25.0, -25.0], 0.22, -0.20, true);
    for _ in 0..20 {
        let _ = engine.render_step(1.0 / 30.0, false);
    }
    let (telem, bytes) = engine.render_step(1.0 / 30.0, true);
    let fly_path = "/tmp/valley_web_fly.ppm";
    write_ppm(fly_path, size[0], size[1], &bytes.unwrap());
    println!(
        "Rendered {fly_path}: hour={:.2} alt={:.1}m ms={:.1}",
        telem.hour, telem.altitude_m, telem.frame_ms
    );
}

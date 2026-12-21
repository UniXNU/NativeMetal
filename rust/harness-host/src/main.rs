// SPDX-License-Identifier: BSD-2-Clause-Patent
//! CLI entry point (`nm-harness`) for NativeMetal host regression & tablet NMRP runner.

use std::env;
use std::path::Path;
use std::time::Duration;

use harness_host::bench::{
    default_scenes, parse_scene, run_cpu_bench, run_rpc_bench, BenchOptions,
};
use harness_host::{
    audit_tier2_rd_manifest, normalize_tier3_metal_trace, run_rpc_bisect_gmem,
    run_rpc_bisect_sysmem, run_rpc_smoke_3d, run_rpc_smoke_frame2,
    verify_fault_isolation_and_recovery, verify_real_gpu_hang_recovery,
    verify_tier1_golden_pixels, NmrpClient,
};

fn usage() {
    eprintln!(
        "Usage: nm-harness <command>\n\
         Commands:\n\
         \x20 --tier1 <dir>                   Verify 7 Tier-1 ShengApiBoundary golden .raw SHA-256s\n\
         \x20 --tier2 <manifest.json>         Audit Tier-2 170-.rd 4-flag manifest (Contract 7)\n\
         \x20 --tier3 <trace.jsonl>           Stream-normalize Tier-3 metal_trace.jsonl\n\
         \x20 --rpc-hello <host:port>         Query tablet pm4-runner HELLO + counters\n\
         \x20 --rpc-recovery <host:port>      Run Contract 5 fault isolation & reset recovery check\n\
         \x20 --rpc-hang <host:port>          Hang the GPU for real: kernel recovery, devcoredump, reset\n\
         \x20 --rpc-smoke-3d <host:port>      Run live Adreno 740 3D Sysmem + GMEM + 3K-dw multi-draw proof\n\
         \x20 --rpc-smoke-frame2 <host:port>  Run live Adreno 740 Frame #2 (VFD/DMA/Bindless/Prefetch/LateZ/3K) proof\n\
         \x20 --rpc-bisect-gmem <host:port>   Run 3 isolated 256x256 GMEM probes (clear/draw/store)\n\
         \x20 --rpc-bisect-sysmem <host:port> Run 3 isolated Sysmem probes (2x-submit / vs_tri / 12-draws)\n\
         \x20 --rpc-bench <host:port> [--freq HZ] [--iters N] [--scene KIND:W:H:COUNT:MODE[:sds][:ubwc]]...\n\
         \x20                                 GPU-time benchmark scenes (A/B with turnip-runner --bench-ab)\n\
         \x20 --cpu-bench <chip_id> [--iters N] [--scene KIND:W:H:COUNT:MODE[:sds][:ubwc]]...\n\
         \x20                                 The bench scenes' CPU stages (record/prepare/serialize/emit), offline"
    );
}

fn rpc_bench(args: &[String]) {
    let mut opts = BenchOptions::default();
    let mut scenes = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let val = it.next();
        let parsed = match (a.as_str(), val) {
            ("--freq", Some(v)) => v.parse().map(|f| opts.freq_hz = Some(f)).is_ok(),
            ("--iters", Some(v)) => v.parse().map(|n| opts.iters = n).is_ok(),
            ("--scene", Some(v)) => parse_scene(v).map(|s| scenes.push(s)).is_some(),
            _ => false,
        };
        if !parsed {
            usage();
            std::process::exit(2);
        }
    }
    if !scenes.is_empty() {
        opts.scenes = scenes;
    }
    let rep = run_rpc_bench(&args[0], Duration::from_secs(30), &opts);
    println!("{}", rep.to_json());
    if !rep.all_passed {
        std::process::exit(1);
    }
}

fn cpu_bench(args: &[String]) {
    let chip = &args[0];
    let chip_id = match chip.strip_prefix("0x") {
        Some(h) => u32::from_str_radix(h, 16).ok(),
        None => chip.parse().ok(),
    };
    let Some(chip_id) = chip_id else {
        usage();
        std::process::exit(2);
    };
    let mut iters = 30usize;
    let mut scenes = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let val = it.next();
        let parsed = match (a.as_str(), val) {
            ("--iters", Some(v)) => v.parse().map(|n| iters = n).is_ok() && iters > 0,
            ("--scene", Some(v)) => parse_scene(v).map(|s| scenes.push(s)).is_some(),
            _ => false,
        };
        if !parsed {
            usage();
            std::process::exit(2);
        }
    }
    if scenes.is_empty() {
        scenes = default_scenes();
    }
    let mut ok = true;
    for o in run_cpu_bench(chip_id, iters, &scenes) {
        ok &= o.ok && o.ib_fnv1a == o.ib_fnv1a_reference;
        println!("{}", o.to_json());
    }
    if !ok {
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        usage();
        std::process::exit(2);
    }
    match args[1].as_str() {
        "--tier1" => {
            let rep = verify_tier1_golden_pixels(Path::new(&args[2]));
            println!("{}", rep.to_json());
        }
        "--tier2" => match audit_tier2_rd_manifest(Path::new(&args[2])) {
            Ok((sum, rep)) => {
                eprintln!(
                    "tier2: total={} decode={} shader={} resource={} pixel_replay={}",
                    sum.rd_total,
                    sum.rd_decode_pass,
                    sum.shader_binding_complete,
                    sum.resource_binding_complete,
                    sum.pixel_replay_available
                );
                println!("{}", rep.to_json());
            }
            Err(e) => {
                eprintln!("tier2 error: {e}");
                std::process::exit(1);
            }
        },
        "--tier3" => {
            let max_lines = args.get(3).and_then(|s| s.parse::<u64>().ok());
            match normalize_tier3_metal_trace(Path::new(&args[2]), max_lines) {
                Ok((_, rep)) => println!("{}", rep.to_json()),
                Err(e) => {
                    eprintln!("tier3 error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "--rpc-hello" => {
            let mut c = NmrpClient::connect(&args[2], Duration::from_secs(5))
                .expect("connect to pm4-runner");
            let hi = c.hello().expect("HELLO failed");
            let ctrs = c.query_counters().unwrap_or_default();
            println!(
                "{{\"chip_id\":\"0x{:08x}\",\"gmem_bytes\":{},\"as_generation\":{},\"max_frame_bytes\":{},\"counters\":{}}}",
                hi.chip_id,
                hi.gmem_bytes,
                hi.address_space_generation,
                hi.max_frame_bytes,
                if ctrs.is_empty() { "{}" } else { ctrs.trim() }
            );
        }
        "--rpc-recovery" => {
            let r = verify_fault_isolation_and_recovery(&args[2], Duration::from_secs(5));
            println!(
                "{{\"result_class\":\"{}\",\"gen_before\":{},\"gen_after\":{},\"poisoned_enforced\":{},\"clean_recovery_verified\":{},\"detail\":\"{}\"}}",
                r.class.as_str(),
                r.gen_before,
                r.gen_after,
                r.poisoned_enforced,
                r.clean_recovery_verified,
                harness_host::report::json_escape(&r.detail)
            );
            if !r.class.is_pass() {
                std::process::exit(1);
            }
        }
        "--rpc-hang" => {
            let r = verify_real_gpu_hang_recovery(&args[2], Duration::from_secs(60), 30_000);
            let dump = r.coredump_json.trim();
            println!(
                "{{\"result_class\":\"{}\",\"hang_error_code\":{},\"hang_elapsed_ms\":{},\"devcoredump_captured\":{},\"kernel_gpu_state\":{},\"post_reset_gpu_write_ok\":{},\"detail\":\"{}\",\"coredump\":{}}}",
                r.class.as_str(),
                r.hang_error_code,
                r.hang_elapsed_ms,
                r.devcoredump_captured,
                r.kernel_gpu_state,
                r.post_reset_gpu_write_ok,
                harness_host::report::json_escape(&r.detail),
                if dump.starts_with('{') { dump } else { "null" }
            );
            if !r.class.is_pass() {
                std::process::exit(1);
            }
        }
        "--rpc-smoke-3d" => {
            let rep = run_rpc_smoke_3d(&args[2], Duration::from_secs(10));
            println!("{}", rep.to_json());
            if !rep.all_passed {
                std::process::exit(1);
            }
        }
        "--rpc-smoke-frame2" => {
            let rep = run_rpc_smoke_frame2(&args[2], Duration::from_secs(10));
            println!("{}", rep.to_json());
            if !rep.all_passed {
                std::process::exit(1);
            }
        }
        "--rpc-bisect-gmem" => {
            let rep = run_rpc_bisect_gmem(&args[2], Duration::from_secs(10));
            println!("{}", rep.to_json());
            if !rep.all_passed {
                std::process::exit(1);
            }
        }
        "--rpc-bisect-sysmem" => {
            let rep = run_rpc_bisect_sysmem(&args[2], Duration::from_secs(10));
            println!("{}", rep.to_json());
            if !rep.all_passed {
                std::process::exit(1);
            }
        }
        "--rpc-bench" => rpc_bench(&args[2..]),
        "--cpu-bench" => cpu_bench(&args[2..]),
        _ => {
            usage();
            std::process::exit(2);
        }
    }
}

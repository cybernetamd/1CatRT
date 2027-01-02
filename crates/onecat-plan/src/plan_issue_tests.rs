// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Planner error-message tests for the issue #2511
// 2x16GB TP2 reserve-bound case: the OOM advice must name the reserve,
// not `--gpu-memory-util` (which is provably inert when physical_cap binds).

use onecat_ops::DeviceInfo;

use super::SM70ExecutionPlan;
use crate::{EngineConfig, ModelConfig};

use serde_json::json;

fn v100_16gb_nvlink(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 16 * 1024 * 1024 * 1024,
            free_vram_bytes: Some(15 * 1024 * 1024 * 1024 + 512 * 1024 * 1024),
            nvlink_peers_mask: all_bits & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-16GB".to_string(),
        })
        .collect()
}

fn qwen4_35b_nvfp4_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 262144,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "mtp_num_hidden_layers": 1
        }
    }))
    .unwrap()
}

#[test]
fn issue_2511_2x16gb_nvlink_tp2_error_names_reserve_not_gmu() {
    let hw = v100_16gb_nvlink(2);
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        max_context: 131_072,
        ..EngineConfig::default()
    };
    let err = SM70ExecutionPlan::resolve(&cfg, &hw, &qwen4_35b_nvfp4_cfg())
        .unwrap_err()
        .to_string();
    assert!(err.contains("insufficient VRAM for KV cache"), "{err}");
    assert!(err.contains("reserve is the limit"), "{err}");
    assert!(!err.contains("higher --gpu-memory-util"), "{err}");
}

#[test]
fn issue_2511_busy_card_keeps_gmu_advice_and_occupancy_hint() {
    // External occupancy binds here, so the reserve claim must not fire
    // (it would contradict the "another process" hint).
    let mut hw = v100_16gb_nvlink(2);
    for d in &mut hw {
        d.free_vram_bytes = Some(6 * 1024 * 1024 * 1024);
    }
    let cfg = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        max_context: 131_072,
        ..EngineConfig::default()
    };
    let err = SM70ExecutionPlan::resolve(&cfg, &hw, &qwen4_35b_nvfp4_cfg())
        .unwrap_err()
        .to_string();
    assert!(err.contains("higher --gpu-memory-util"), "{err}");
    assert!(err.contains("another process"), "{err}");
    assert!(!err.contains("reserve is the limit"), "{err}");
}

PROFILES: dict[str, dict] = {
    "enterprise_qa_qwen_v1": {
        "provider": "qwen",
        "model": "qwen3-8b",
        "temperature": 0,
        "max_tokens": 1024,
        "extra_body": {"enable_thinking": False},
    },
    "enterprise_qa_qwen36_plus_v1": {
        "provider": "qwen",
        "model": "qwen3.6-plus",
        "temperature": 0,
        "max_tokens": 1024,
        "extra_body": {"enable_thinking": False},
    },
}

# QoS Scheduler for vLLM-HUST

This scheduling policy orders requests using TTFT, TBT, and TTLT deadlines.

**Status: request-level SLO validation, monotonic deadline tracking, and ordering keys are installable and tested; vLLM API/scheduler attachment remains blocked until `HOST_CONTRACT.md` is implemented.**

Source migrations must preserve authorship, license notices, tests, constraints, and evidence.

## Extension framework

Extension ID: `org.vllm-hust.qos-scheduler`

This repository follows the vLLM-HUST Extension Template. The current package
is deliberately `import_only`: it can be built, installed, discovered, and
inspected, but Extension Manager must refuse enablement until host integration,
compatibility evidence, and tests are in place.

```bash
python -m pip install "vllm-hust-ext @ git+https://github.com/vLLM-HUST/extension-manager.git@main"
python -m pip install -e ".[test]"
vllm-hust-ext extension inspect org.vllm-hust.qos-scheduler
vllm-hust-ext extension check org.vllm-hust.qos-scheduler
pytest -q
```

The static Manifest 0.2 descriptor lives inside the Python distribution under
`src/`. Installation alone changes no vLLM behavior.

## Evidence scope

Performance results apply only to the tested workloads and configurations.

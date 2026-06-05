project/
│
├── metrics/
│   ├── __init__.py
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── precision.py
│   │   ├── recall.py
│   │   └── entity.py
│   │
│   ├── context/
│   │   ├── __init__.py
│   │   ├── precision.py
│   │   ├── recall.py
│   │   └── utilization.py
│   │
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── correctness.py
│   │   ├── relevance.py
│   │   ├── faithfulness.py
│   │   └── similarity.py
│   │
│   ├── advanced/
│   │   ├── __init__.py
│   │   ├── noise.py
│   │   ├── rubrics.py
│   │   └── multimodal.py
│   │
│   └── base.py   # shared Metric classes
│
├── tests/
│   ├── test_rag.py
│
└── data/
    └── test_cases.json

NOTE :
This repository demonstrates a modularized Custom RAG evaluation framework built around a reusable metrics architecture
covering retrieval, context, generation, and advanced evaluation layers.

The system is designed with extensibility in mind, allowing additional RAG providers and LLM-based systems to be
integrated into the same evaluation pipeline without changes to the core metric framework.

The dataGeneration module provides utilities for generating structured evaluation datasets to support functional
testing, performance analysis, and robustness evaluation, including scenarios such as edge cases and potential
security-related failure modes.

The otherRagLLMs module contains baseline implementations of Open Source RAG and simple LLM-based generation,
used as reference systems for comparative evaluation against the Custom RAG pipeline.

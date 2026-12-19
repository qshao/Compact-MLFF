# Compact-MLFF architecture

## Study boundaries

```mermaid
flowchart TD
    A[Configuration + grouped development inputs] --> B[Validate roles and domain]
    B --> C[Calibrate reference on pool anchors]
    C --> D[Ledger of selected labels]
    D --> E[Fit compact candidates]
    E --> F[Development validation and coverage]
    F --> G{Stop or continue?}
    G -->|Continue| H[Pool or cheap geometry proposals]
    H --> I[Screen, rank and budget]
    I --> J[Acquire selected labels]
    J --> D
    G -->|Stop| K{Eligible candidate?}
    K -->|No| L[NO_MATCH with evidence]
    K -->|Yes| M[Model passport and payload]
    M --> N[Independent confirmation]
    O[New confirmation groups] --> N
    N --> P[Record outcome]
```

Pool anchors support calibration and training. Validation feedback can influence ordinary development decisions. Confirmation has no return path to selection. Geometry-only jobs stop with a shortlist before label acquisition. Fixed benchmark replay uses separate allocation rules and freezes predictions before scoring.

## One acquisition round

```mermaid
sequenceDiagram
    participant R as run
    participant C as control
    participant P as scoring policy
    participant L as label ledger
    participant B as backend
    R->>C: Training state, coverage and remaining budget
    C->>P: Candidate metrics within constraints
    P-->>C: Finite score
    C-->>R: Selected identifiers and costs
    R->>L: Request selected labels
    alt Verified record exists
        L-->>R: Reuse checked record
    else New label
        L->>B: Evaluate geometry or read stored data
        B-->>L: Energy, forces and provenance
        L-->>R: Persist and debit
    end
    R->>R: Fit and assess candidates
```

## Where to change behavior

Modules below are under compact_mlff.study unless fully qualified.

| Responsibility | Modules | Evidence to inspect |
|---|---|---|
| CLI, editor, input roles and chemistry | cli, interface, examples, schema, inputs, chemistry | Configuration, plan and contract |
| Proposals, local environments and MD | generation, shortlist, geometry, targeting, sampling, design | Operation counts, rejections, selected parents |
| References and correction | methods, fidelity, compact_mlff_engines | Method fingerprints, anchor checks and verified labels |
| Acquisition and termination | control, design, run, compact_mlff.plugins | Costs, coverage, choices and stop reason |
| Estimators and model selection | trials, models, native, network, search, compact_mlff.backends | Assessments, serialized bytes and eligibility |
| Export, deployment and independent tests | storage, bundle, report, deploy, evidence, benchmark, comparison | Inventory, passport, comparison and prediction records |

The CPU entry point loads optional engine code only when needed for the selected workflow. The historical research commands and native backends have additional resource requirements. A study directory is a single-writer workspace. Use a new directory for each changed contract.

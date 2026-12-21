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

## Stored-label revision

The uncertainty package separates the input contract (protocol), grouped calibration (risk), candidate ranking and targeted proposals (selection), diagnosis and controlled fits (revision), the replay loop (replay), and evidence checks (report and audit). Each arm shares an initial training draw. A score record is persisted before evaluating acquired labels. The independent confirmation reader checks the frozen export against the original protocol and screens all development inputs and generated proposals for overlap. See [revision workflows](UNCERTAINTY.md).

## Portable development lifecycle

The [portable workflow](PORTABLE.md) converts a recipe into a hashed manifest, development files and a checked study configuration. Preflight reports offline readiness separately from external engine prerequisites. The registry binds the winning study to its input hashes and keeps the original model bundle unchanged. Its deployment record adds a local support profile and application metrics. A successful comparison moves the active pointer under a file lock. Rollback selects the previous snapshot. The registry prediction path checks local support before opening the model.

The [adapter examples](../../examples/adapters/portable_fixtures.py) implement trusted readers, calculator factories, CPU trainers and validation checks. These callbacks are separate from [ranking plugins](PLUGINS.md). Discovery reads package metadata. Calling an adapter executes installed code.

## Monitored development and transfer

The project runner in portfolio.workflow connects study inputs, coverage, optional auto.workflow selection and runtime.campaign sampling. The campaign records the active model digest and the last accepted restart. runtime.guard evaluates physical signals at block boundaries. runtime.revision screens candidates and compares guarded repairs before a trial can replace the active model. Replay reads the campaign evidence without a reference engine.

The science.transfer workflow consumes stored development studies independently. It locks the selected ASE model before validation and evaluates exclusions using a fixed local baseline. The native plugin consumes exported neural models. See [rc15 scope and evidence](RC15.md).

## Ionic inference

The [MgCl₂ calculator and module map](IONIC.md) describe the optional dense ASE path. Calibration, campaign scheduling and the large-cell LAMMPS mesh remain in the research tree.

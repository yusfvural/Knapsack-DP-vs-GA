# Architecture Documentation

## Design Philosophy

This project is designed as a **research-oriented benchmark framework**, not a simple homework implementation. Every architectural decision prioritizes:

1. **Modularity** — Each component has a single, well-defined responsibility
2. **Extensibility** — New algorithms and operators can be added without modifying existing code
3. **Reproducibility** — All experiments are deterministically reproducible via seeded RNG
4. **Measurability** — Performance profiling is orthogonal to algorithm logic

---

## Design Patterns

### Strategy Pattern (GoF)

All interchangeable behaviors are encapsulated behind abstract interfaces:

- **Solvers**: `BaseSolver` → `DPSolver`, `GASolver`
- **Selection**: `SelectionStrategy` → `TournamentSelection`, `RouletteWheelSelection`
- **Crossover**: `CrossoverStrategy` → `SinglePointCrossover`, `UniformCrossover`
- **Mutation**: `MutationStrategy` → `BitFlipMutation`
- **Exporters**: `BaseExporter` → `CSVExporter`, `JSONExporter`, `LaTeXTableExporter`

This allows the `ExperimentRunner` to work with any solver without knowing its implementation.

### Dependency Injection

The `GASolver` receives its operators through constructor injection:

```python
solver = GASolver(
    selection=TournamentSelection(tournament_size=5),
    crossover=UniformCrossover(swap_probability=0.5),
    mutation=BitFlipMutation(),
    elitism=ElitismStrategy(elite_count=2),
)
```

This decoupling enables testing each operator independently and mixing operators freely.

### Context Manager Protocol

Performance measurement uses Python's context manager protocol:

```python
with Timer() as t, MemoryTracker() as m:
    solution = solver.solve(instance)
# t.elapsed_s and m.peak_mb are now available
```

This ensures measurement boundaries are precise and resources are properly cleaned up.

### Immutable Domain Models

`Item` and `KnapsackInstance` are frozen dataclasses, ensuring:
- No accidental mutation during algorithm execution
- Safe sharing between solver instances
- Hashability for caching if needed

---

## Module Dependency Graph

```
experiments/
    └── src/benchmark/ExperimentRunner
            ├── src/generators/BaseGenerator
            ├── src/solvers/BaseSolver
            │   ├── src/solvers/DPSolver
            │   └── src/solvers/GASolver
            │       └── src/ga/* (operators)
            ├── src/benchmark/Timer
            ├── src/benchmark/MemoryTracker
            ├── src/benchmark/MetricsCalculator
            ├── src/exporters/BaseExporter
            └── src/visualization/*
```

Dependencies flow **inward**: outer layers depend on inner abstractions, never on concrete implementations.

---

## Adding a New Algorithm

To add a new solver (e.g., Simulated Annealing):

1. Create `src/solvers/sa_solver.py`
2. Implement `BaseSolver` interface
3. Register in `src/solvers/__init__.py`
4. Add to solver list in experiment runner

No changes to the benchmark framework, visualization, or export systems required.

---

## Adding a New GA Operator

To add a new crossover operator (e.g., Two-Point Crossover):

1. Create the class in `src/ga/crossover.py`
2. Implement `CrossoverStrategy` interface
3. Inject into `GASolver` via constructor

No changes to `GASolver` internals required.

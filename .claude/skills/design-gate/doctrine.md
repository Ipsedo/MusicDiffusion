# Design doctrine

Reference of skill `design-gate` and of the `cleaner` agents. Normative. The developer judges code
on its beauty: object design, functional purity, modular architecture. A change that works but
degrades the design is a rejected change.

## Vocabulary

- **Shared surface**: every non-private element of a class or module-level function referenced by
  two or more other files, and everything a package `__init__.py` re-exports. Elements: methods,
  properties and attributes without a leading underscore, constructors, module-level functions and
  constants, pydantic fields, type aliases, abstract interface, default arguments. A `_name`
  member read from a subclass is part of the surface of its base.
- **Owner**: the class that holds a piece of state. Behaviour over that state belongs to it.
- **Collaborator**: an object a class needs for its whole life. **Operand**: a value a single call
  works on.
- **Usage leak**: anything in a class that exists only because one particular caller needs it
  (probe, test, training loop, plot, notebook).
- **Patch**: an ad hoc element (flag, default, special case, extra accessor) whose only
  justification is avoiding a redesign.

## Invariants

Non-negotiable. A design that violates one is not an option to present: redesign until none is
violated, or state that no compliant design was found and ask.

### Tell, don't ask

The computation lives in the owner, which exposes the *result* or the *behaviour*. Violation:
the **accessor exporting state** for a caller to compute on.

- Smell: a property or `get_x()` followed, at the call site, by arithmetic or branching on `x`.
- Smell: two callers repeating the same derivation from the same accessor.
- Legitimate: returning a value that *is* the class's product (a network's output, a sample, a
  metric's value, an immutable value object handed over whole).
- Test: "would the caller break if the owner changed its internal representation?" Yes ⟹
  violation.

### Constructor injection

A collaborator, or a configuration value stable for the object's life, enters through the
constructor and is stored as a member. Method parameters are operands only. Violations: the
**attribute set after construction**, the **threaded parameter**, the module-level global.

- Smell: a method parameter that every call site passes with the same value.
- Smell: a parameter threaded through N intermediate signatures to reach its real consumer.
- A constructor grown unreadable calls for a cohesive value type grouping what belongs together
  (the `*Options` models are such types).

### No usage leak

A class carries nothing that exists for one particular caller. A probe-only, test-only,
training-only or plotting-only need is solved outside the class: a dedicated collaborator, an
abstraction both sides depend on, a subclass in the caller's module, or a pure function over the
existing surface.

- In this codebase: a network holds the model and what generation needs; the training loop's
  bookkeeping, a probe's reading and a figure live with their caller.
- Test: "delete that caller — is this member dead?" Yes ⟹ violation.

### Minimal signatures

A new need is a new type or a new responsibility. Violations: the **mode flag** (boolean or enum
parameter selecting a behaviour), the optional parameter, the default argument added to spare the
existing call sites.

- Smell: `def f(..., with_x: bool = False)`; `if mode:` at the top of a method.
- Smell: a default argument whose value is the "old behaviour"; `x: T | None = None` meaning
  "compute it yourself".
- Two behaviours ⟹ two named functions, or polymorphism, or a strategy injected by the
  constructor.

## Compatibility

No backward compatibility: a dataset or checkpoint format that changes is not read through a
fallback. `README.md` says what must be regenerated; an old checkpoint is probed or listened to
with the code of its commit, in a git worktree.

## Judgement criteria

Weigh them; justify in one line each when relevant.

- **Single responsibility**: one reason to change per class. A stateful thing named "And",
  "Manager", "Helper", "Utils" is a warning.
- **Cohesion**: every member is used by most methods. A member used by one method is an operand
  or belongs to another class.
- **Dependency direction**: `data → networks → options → saver, train, generate → __main__`,
  never upward. A subpackage is used through what its `__init__.py` exports.
- **Composition over inheritance**: inherit only for a genuine substitutable interface or from
  `nn.Module`, never to share code.
- **Immutability**: an argument is never mutated; a tensor operation returns a new tensor rather
  than writing in place into one the caller holds; a value is returned, never written into a
  parameter. Constants are `Final`.
- **Functional core**: computations (losses, schedules, transforms, statistics) are pure functions
  of their arguments; side effects (I/O, optimiser steps, logging, plotting) sit at the edge.
- **Explicit types**: every signature fully annotated; a shape or a range the type cannot carry is
  asserted at entry. A type is never widened (`Any`, `| None`) to make something pass.
- **Semantic naming**: a name states what the thing *is* in the domain (noise level, velocity,
  magnitude, reference chunk), not how it is used here.
- **Leanest variant**: every abstraction is justified by a present need. No speculative
  generality, no layer that only forwards.
- **Symmetry**: sibling classes (the two diffusers, the convolution blocks, the normalisations)
  keep parallel shapes. A change to one sibling's surface is a question about all of them.

## Decision procedure

1. **Locate the need's owner**: the class that holds the state or the knowledge; the change goes
   there. No class owns it ⟹ the missing thing is a type, not a method on a neighbour.
2. **Classify what crosses**: collaborator (constructor) or operand (parameter).
3. **Enumerate designs**, at least two real ones for a shared surface: behaviour moved into the
   owner, new value type, new injected collaborator, new abstraction, pure function. A property
   or one more parameter is a candidate only if it passes the four invariants.
4. **Check the four invariants** on each; discard violators.
5. **Rank the survivors** on the judgement criteria. State the cost: files touched, call sites
   rewritten, siblings to realign, tests to move. The cheapest diff is never an argument by
   itself.
6. **Gate**: `SKILL.md` § Gate.

Rationale: φsystems-of-compensations, φattractors

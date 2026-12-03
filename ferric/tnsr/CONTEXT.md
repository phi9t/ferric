# tnsr

`tnsr` is the inspectable tensor and transformer context used to study model
semantics, automatic differentiation, execution, and foundation-model
parallelism.

## Language

**Causal GQA semantics**:
The mathematical rules for grouped query-head mapping, scaled scores, causal
visibility, stable normalization, value mixing, and their gradients, independent
of sequence ownership.
_Avoid_: GQA kernel, attention implementation

**Attention layout**:
The arrangement and ownership of query, key, and value sequence positions
presented to causal GQA semantics. Ordinary and context-parallel attention are
distinct attention layouts.
_Avoid_: GQA mode, attention format

**Query block**:
A contiguous interval of globally positioned queries evaluated against the
causally visible portion of global keys and values.
_Avoid_: local attention, rank attention

**Executable derivation**:
A transformer computation whose code follows the mathematical derivation in
order, keeping shapes, ownership, intermediate quantities, and gradients visible
where they are used. Prefer an explicit derivation for each operation variant
over a compressed shared abstraction when it makes the math easier to read,
verify, trace, or modify. In particular keep individual activation forward and
backward implementations and ordinary/context-parallel attention derivations.
_Avoid_: generic math pipeline, strategy machinery

**Named dimension**:
The semantic role of a tensor axis—such as batch, sequence, hidden, query head,
KV head, or head dimension—represented independently from its runtime extent.
_Avoid_: axis number, positional dimension

**Operation variant**:
A distinct mathematical operation with its own readable implementation, chosen
by the caller or type system rather than by runtime mode flags inside a generic
operation.
_Avoid_: operation mode, strategy branch


**Model definition**:
A concrete architecture-specific composition of operations in the order of
the mathematical derivation. Configuration describes valid model dimensions
and constants; it is not a switchboard of unrelated model architectures.
_Avoid_: universal transformer factory, framework-controlled forward hooks

**Execution boundary**:
The ownership seam for device, storage, precision, kernel selection, and
communication. Mathematical operations stay explicit above this boundary;
execution observations identify the physical path below it.
_Avoid_: hidden device fallback, model-level backend flags

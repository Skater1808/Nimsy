# Nimsy

JIT-kompilierte, statisch typisierte Programmiersprache für KI/ML — Prototyp v0.1.

## Features (v0.1)

- Einrückungsbasierte Syntax
- Statische Typen: `Int`, `Float`, `Tensor[d0, d1, …]`
- Native Matrixmultiplikation (`@`)
- Typ- und Shape-Prüfung mit visuellen Fehlermeldungen
- CPU-Interpreter mit `ndarray`

## Build

```bash
cargo build --release
```

## Usage

```bash
cargo run -- run examples/matmul_ok.nim
cargo run -- check examples/matmul_shape_error.nim
```

## Example

```nimsy
let a: Tensor[3, 4] = zeros()
let b: Tensor[4, 2] = ones()
let c: Tensor[3, 2] = a @ b
```

## Architecture

```
Source → Lexer → Parser → AST → TypeChecker → ShapeChecker → Evaluator
```

Future modules (stubs in v0.1): JIT, GPU backends, Autograd, Python bridge, Data streams.

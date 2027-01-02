# Standalone Model Explorer Comparison Harness

Model Explorer (`ai-edge-model-explorer-visualizer`) is **not** shipped in the MSV production bundle or `frontend/package.json`.

Instead, this isolated directory lets developers compare MSV's Graph v2 and React Flow + ELK projection against Model Explorer's graph adapter on built-in and synthetic fixtures, using differences to uncover and fix React Flow bugs (such as graph identity, grouping, edge evidence, and layout routing).

## Usage

Run Graph v2 vs React Flow vs ME adapter parity across all built-in models (no ME binary required):

```sh
node tools/me-compare/compare-parity.mjs
```

If your organization permits installing Model Explorer locally for visual side-by-side inspection, install it inside `tools/me-compare/` only so `frontend/package.json` and `frontend/dist/` remain completely free of ME dependencies and assets.

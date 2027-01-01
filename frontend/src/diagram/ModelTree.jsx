import { useState } from "react";
import { graphChildren, graphNodeAt } from "../structure/graph/selectors.js";

function Branch({ graph, node, selected, onSelect }) {
  const [open, setOpen] = useState(false);
  const children = graphChildren(graph, node.id);
  return <li>
    {children.length > 0 && <button aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "−" : "+"}</button>}
    <button aria-current={selected === node.id} onClick={() => onSelect(node.id)}>{node.name || node.id}</button>
    {open && <ul>{children.map(child => <Branch key={child.id} graph={graph} node={child} selected={selected} onSelect={onSelect}/>)}</ul>}
  </li>;
}

export default function ModelTree({ graph, selected, onSelect, english }) {
  const links = selected ? graph.edges.filter(e => e.kind === "dataflow" && (e.target === selected || e.source === selected)) : [];
  return <nav className="model-tree" aria-label={english ? "Model tree" : "模型树"}>
    {links.map(edge => {
      const input = edge.target === selected;
      const id = input ? edge.source : edge.target;
      return <button key={edge.id} onClick={() => onSelect(id)}>
        {input ? (english ? "Input" : "输入") : (english ? "Output" : "输出")} · {graphNodeAt(graph, id)?.name || id}
      </button>;
    })}
    <ul>{graphChildren(graph, graph.root_id).map(node =>
      <Branch key={node.id} graph={graph} node={node} selected={selected} onSelect={onSelect}/>)}</ul>
  </nav>;
}

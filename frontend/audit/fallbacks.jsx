// Component states that the model-ready workspace normally bypasses.
import { createRoot } from "react-dom/client";
import EmptyState from "../src/components/EmptyState.jsx";
import ShapeFlow from "../src/components/ShapeFlow.jsx";
import AttributeGrid from "../src/components/AttributeGrid.jsx";

const host = document.createElement("section");
host.id = "component-probe";
document.body.append(host);
createRoot(host).render(<>
  <EmptyState />
  <ShapeFlow attributes={{ input_shape: "[1,2]", output_shape: "[1,3]" }} />
  <AttributeGrid attributes={{ groups: 7 }} />
</>);

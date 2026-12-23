import xml.etree.ElementTree as ET
import shutil
import math
from pathlib import Path

path = Path("models/helipad_collision/meshes/helipad_collision.dae")

# Preserve original mesh
backup = path.with_suffix(".dae.bak")
shutil.copy2(path, backup)
print(f"Backup created: {backup}")

tree = ET.parse(path)
root = tree.getroot()

ns_uri = "http://www.collada.org/2005/11/COLLADASchema"
ns = {"c": ns_uri}
ET.register_namespace("", ns_uri)

def tag(name):
    return f"{{{ns_uri}}}{name}"

mesh = root.find(".//c:geometry/c:mesh", ns)
if mesh is None:
    raise RuntimeError("COLLADA mesh geometry not found")

# Read original positions
position_source = mesh.find("c:source[@id='positions']", ns)
if position_source is None:
    raise RuntimeError("Position source not found")

position_array = position_source.find("c:float_array", ns)
positions = list(map(float, position_array.text.split()))

vertices = [
    tuple(positions[i:i+3])
    for i in range(0, len(positions), 3)
]

# Read original triangles
triangles = mesh.find("c:triangles", ns)
if triangles is None:
    raise RuntimeError("Triangle geometry not found")

vertex_input = triangles.find("c:input[@semantic='VERTEX']", ns)
if vertex_input is None:
    raise RuntimeError("VERTEX input not found")

p = triangles.find("c:p", ns)
indices = list(map(int, p.text.split()))

if len(indices) != 36:
    raise RuntimeError(f"Expected 36 indices, found {len(indices)}")

# Calculate one flat normal for each of the six faces.
def face_normal(a, b, c):
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]

    n = [
        u[1]*v[2] - u[2]*v[1],
        u[2]*v[0] - u[0]*v[2],
        u[0]*v[1] - u[1]*v[0]
    ]

    length = math.sqrt(sum(x*x for x in n))
    if length < 1e-12:
        raise RuntimeError("Degenerate triangle found")

    return [x / length for x in n]

normals = []
interleaved_indices = []

# Each face consists of two triangles (six vertex indices).
for face in range(6):
    face_indices = indices[face*6:(face+1)*6]

    a = vertices[face_indices[0]]
    b = vertices[face_indices[1]]
    c = vertices[face_indices[2]]

    normal = face_normal(a, b, c)
    normal_index = len(normals)
    normals.append(normal)

    for vertex_index in face_indices:
        interleaved_indices.extend([vertex_index, normal_index])

# Remove an existing normals source if repairing more than once.
for source in list(mesh.findall("c:source", ns)):
    if source.get("id") == "normals":
        mesh.remove(source)

# Create the normal source.
normal_source = ET.Element(tag("source"), {"id": "normals"})

normal_array = ET.SubElement(
    normal_source,
    tag("float_array"),
    {"id": "normals-array", "count": str(len(normals)*3)}
)

normal_array.text = " ".join(
    f"{value:.9f}" for normal in normals for value in normal
)

technique = ET.SubElement(normal_source, tag("technique_common"))
accessor = ET.SubElement(
    technique, tag("accessor"),
    {"source": "#normals-array", "count": str(len(normals)), "stride": "3"}
)

for axis in ("X", "Y", "Z"):
    ET.SubElement(accessor, tag("param"), {"name": axis, "type": "float"})

# Insert the normals source before the vertices element.
vertices_element = mesh.find("c:vertices", ns)
if vertices_element is None:
    raise RuntimeError("Vertices element not found")

mesh.insert(list(mesh).index(vertices_element), normal_source)

# Add NORMAL input with offset 1.
normal_input = ET.Element(
    tag("input"),
    {"semantic": "NORMAL", "source": "#normals", "offset": "1"}
)
triangles.append(normal_input)

# Interleave vertex and normal indices.
p.text = " ".join(map(str, interleaved_indices))

tree.write(path, encoding="UTF-8", xml_declaration=True)

print("\nMesh repaired successfully.")
print("Vertices:", len(vertices))
print("Normals:", len(normals))
print("Triangles:", len(indices)//3)
print("Backup:", backup)

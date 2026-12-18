"""Robot-asset specifications shared by simulation, collection and calibration.

This module deliberately has no simulator dependency.  It is the single place
where a robot-specific configuration names a URDF and (optionally) constrains
which URDF joints are actuated.  All consumers can therefore use the same
joint order without embedding robot names in their implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree as ET


_ONE_DOF_TYPES = frozenset(("revolute", "continuous", "prismatic"))


@dataclass(frozen=True)
class UrdfJoint:
    """A one-DoF joint described by a URDF, in declaration order."""

    name: str
    joint_type: str
    parent: str
    child: str
    axis: tuple[float, float, float]
    lower: float | None = None
    upper: float | None = None
    effort: float | None = None
    velocity: float | None = None
    mimic: str | None = None
    # ``<dynamics>`` values are the manufacturer-declared viscous damping and
    # Coulomb friction.  Identification treats them as part of the nominal
    # model, so they are carried alongside the limits rather than discarded.
    damping: float | None = None
    friction: float | None = None

    @property
    def is_one_dof(self) -> bool:
        return self.joint_type in _ONE_DOF_TYPES


@dataclass(frozen=True)
class AssetSpec:
    """Configuration for a robot asset.

    ``active_joints`` is intentionally optional.  Empty means discover every
    non-mimic revolute/continuous/prismatic joint from the URDF.  When it is
    specified it is also the public state/input order used by trajectories and
    datasets; this is required whenever a source dataset uses a distinct order.
    """

    name: str
    urdf_path: Path
    active_joints: tuple[str, ...] = ()
    base_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_quaternion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    self_collisions: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolve_active_joints(self) -> tuple[UrdfJoint, ...]:
        """Return configured active joints, validating names and joint types."""
        discovered = discover_urdf_joints(self.urdf_path)
        selectable = [joint for joint in discovered if joint.is_one_dof and joint.mimic is None]
        by_name = {joint.name: joint for joint in selectable}
        names = self.active_joints or tuple(joint.name for joint in selectable)
        if not names:
            raise ValueError(f"Asset {self.name!r} has no non-mimic 1-DoF URDF joints")
        missing = [name for name in names if name not in by_name]
        if missing:
            available = ", ".join(by_name) or "<none>"
            raise ValueError(
                f"Asset {self.name!r} selects unsupported joints {missing}; available: {available}"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"Asset {self.name!r} contains duplicate active joint names")
        return tuple(by_name[name] for name in names)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(joint.name for joint in self.resolve_active_joints())

    def rotor_coupling(self) -> dict[str, dict[str, float]]:
        """Rotors that do not turn with their own joint alone, from the asset YAML's ``rotor_coupling``.

        ``rotor_coupling: {A3: {A2: 1.0, A3: 1.0}}`` says that the rotor whose reflected inertia is declared on
        joint ``A3`` turns with ``dq_A2 + dq_A3`` (a parallelogram arm whose axis-3 motor drives the absolute
        forearm angle).  With the coupling matrix ``C`` (identity rows for every joint not listed) the rotors add
        ``C^T diag(J) C`` to the joint-space inertia instead of ``diag(J)``.  Empty when the asset declares none.
        """
        raw = self.metadata.get("rotor_coupling") or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Asset {self.name!r} rotor_coupling must map a joint to {{joint: coefficient}}")
        names = set(self.joint_names)
        result: dict[str, dict[str, float]] = {}
        for rotor, row in raw.items():
            if rotor not in names or not isinstance(row, dict) or not row:
                raise ValueError(f"Asset {self.name!r} rotor_coupling: {rotor!r} is not an active joint "
                                 f"with a {{joint: coefficient}} mapping")
            unknown = [joint for joint in row if joint not in names]
            if unknown:
                raise ValueError(f"Asset {self.name!r} rotor_coupling[{rotor!r}] names unknown joints {unknown}")
            if not float(row.get(rotor, 0.0)):
                raise ValueError(f"Asset {self.name!r} rotor_coupling[{rotor!r}] needs a nonzero own coefficient")
            result[str(rotor)] = {str(joint): float(value) for joint, value in row.items()}
        return result

    def validate_resources(self) -> tuple[Path, ...]:
        """Validate every mesh referenced by this portable robot description.

        ``package://`` references use the optional ``package_roots`` mapping in
        the asset YAML.  Relative paths are deliberately resolved from the
        URDF itself, not the process working directory, so asset folders remain
        relocatable across developer machines and CI.
        """
        package_roots = self.metadata.get("package_roots", {})
        if package_roots is None:
            package_roots = {}
        if not isinstance(package_roots, dict) or not all(
            isinstance(name, str) and isinstance(path, str)
            for name, path in package_roots.items()
        ):
            raise ValueError(f"Asset {self.name!r} package_roots must map package names to paths")
        resolved: list[Path] = []
        root = ET.parse(self.urdf_path).getroot()
        for mesh in root.findall(".//mesh"):
            filename = mesh.get("filename")
            if not filename:
                raise ValueError(f"Asset {self.name!r} contains a mesh with no filename")
            path = _resolve_mesh_path(self.urdf_path, filename, package_roots)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Asset {self.name!r} references a missing mesh: {filename} -> {path}"
                )
            resolved.append(path)
        return tuple(resolved)


def discover_urdf_joints(urdf_path: str | Path) -> tuple[UrdfJoint, ...]:
    """Parse the joint declarations of a URDF without requiring a simulator.

    This supports ordinary URDF files.  Xacro must be expanded before use so
    that discovery and Newton receive exactly the same robot description.
    """
    path = Path(urdf_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"URDF does not exist: {path}")
    root = ET.parse(path).getroot()
    if root.tag != "robot":
        raise ValueError(f"Expected a <robot> root in {path}, got <{root.tag}>")

    properties: dict[str, float] = {}
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "property":
            continue
        name, value = element.get("name"), element.get("value")
        if name and value:
            properties[name] = _xacro_float(value, properties)

    joints: list[UrdfJoint] = []
    for element in root.findall("joint"):
        name = element.get("name")
        joint_type = element.get("type")
        parent = element.find("parent")
        child = element.find("child")
        if not name or not joint_type or parent is None or child is None:
            raise ValueError(f"Malformed joint declaration in {path}")
        parent_link = parent.get("link")
        child_link = child.get("link")
        if not parent_link or not child_link:
            raise ValueError(f"Joint {name!r} in {path} has an invalid parent/child")
        axis_element = element.find("axis")
        axis_text = "1 0 0" if axis_element is None else axis_element.get("xyz", "1 0 0")
        try:
            axis_values = tuple(float(value) for value in axis_text.replace(",", " ").split())
        except ValueError as exc:
            raise ValueError(f"Joint {name!r} has invalid axis {axis_text!r}") from exc
        if len(axis_values) != 3:
            raise ValueError(f"Joint {name!r} axis must contain three values")
        limit = element.find("limit")
        mimic = element.find("mimic")
        dynamics = element.find("dynamics")
        joints.append(
            UrdfJoint(
                name=name,
                joint_type=joint_type,
                parent=parent_link,
                child=child_link,
                axis=axis_values,  # type: ignore[arg-type]
                lower=_optional_float(limit, "lower", properties),
                upper=_optional_float(limit, "upper", properties),
                effort=_optional_float(limit, "effort", properties),
                velocity=_optional_float(limit, "velocity", properties),
                mimic=None if mimic is None else mimic.get("joint"),
                damping=_optional_float(dynamics, "damping", properties),
                friction=_optional_float(dynamics, "friction", properties),
            )
        )
    return tuple(joints)


def load_asset_spec(path: str | Path) -> AssetSpec:
    """Load one portable asset YAML file.

    Relative ``urdf`` paths are resolved relative to the YAML file, making an
    asset folder relocatable.  A minimal file is simply ``name`` plus ``urdf``.
    """
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is part of normal runtime
        raise ImportError("Loading an asset YAML requires PyYAML (pip install pyyaml)") from exc
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Asset spec must be a mapping: {source}")
    data = raw.get("asset", raw)
    if not isinstance(data, dict):
        raise ValueError(f"Asset section must be a mapping: {source}")
    name = _required_string(data, "name", source)
    urdf_text = _required_string(data, "urdf", source)
    urdf_path = (source.parent / urdf_text).resolve() if not Path(urdf_text).is_absolute() else Path(urdf_text)
    active = data.get("active_joints", ())
    if active is None:
        active = ()
    if not isinstance(active, list) or not all(isinstance(item, str) for item in active):
        raise ValueError(f"active_joints must be a list of joint names: {source}")
    base = data.get("base", {})
    if not isinstance(base, dict):
        raise ValueError(f"base must be a mapping: {source}")
    position = _float_tuple(base.get("position", (0.0, 0.0, 0.0)), 3, "base.position", source)
    quaternion = _float_tuple(base.get("quaternion", (0.0, 0.0, 0.0, 1.0)), 4, "base.quaternion", source)
    gravity = _float_tuple(data.get("gravity", (0.0, 0.0, -9.81)), 3, "gravity", source)
    known = {"name", "urdf", "active_joints", "base", "gravity", "self_collisions"}
    return AssetSpec(
        name=name,
        urdf_path=urdf_path,
        active_joints=tuple(active),
        base_position=position,  # type: ignore[arg-type]
        base_quaternion=quaternion,  # type: ignore[arg-type]
        gravity=gravity,  # type: ignore[arg-type]
        self_collisions=bool(data.get("self_collisions", False)),
        metadata={key: value for key, value in data.items() if key not in known},
    )


#: Environment variable listing further asset registries (see :meth:`AssetRegistry.for_repository`).
ASSET_DIRS_ENV = "ELASTIC_SIM_ASSET_DIRS"


class AssetRegistry:
    """A small filesystem registry for config-only robot definitions."""

    def __init__(self, spec_directories: Iterable[str | Path]):
        self.spec_directories = tuple(Path(item).expanduser().resolve() for item in spec_directories)

    @classmethod
    def for_repository(cls, repository_root: str | Path | None = None) -> "AssetRegistry":
        """The repository's ``assets/robots``, then every directory in ``$ELASTIC_SIM_ASSET_DIRS``.

        ``ELASTIC_SIM_ASSET_DIRS`` is a path list (``:``-separated, ``;`` on
        Windows) of further registries searched after the built-in one, e.g. a
        private assets checkout.  An asset name found twice is an error.
        """
        registry = cls._repository_registry(repository_root)
        extra = tuple(item for item in os.environ.get(ASSET_DIRS_ENV, "").split(os.pathsep) if item.strip())
        return cls(registry.spec_directories + tuple(Path(item) for item in extra)) if extra else registry

    @classmethod
    def _repository_registry(cls, repository_root: str | Path | None = None) -> "AssetRegistry":
        if repository_root is not None:
            root = Path(repository_root).expanduser().resolve()
            return cls((root / "assets" / "robots",))

        # Source-tree execution keeps the historical lookup.  Installed ROS 2
        # packages place the same registry below the ament share directory, so
        # discover that location lazily and use it when the source tree is not
        # present (for example from ``ros2 run``).
        source_root = Path(__file__).resolve().parents[2]
        source_assets = source_root / "assets" / "robots"
        if source_assets.is_dir():
            return cls((source_assets,))
        try:
            from ament_index_python.packages import get_package_share_directory

            share = Path(get_package_share_directory("elastic_robot_sim"))
        except (ImportError, KeyError, LookupError):
            share = None
        if share is not None:
            return cls((share / "assets" / "robots",))
        return cls((source_assets,))

    def available(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for directory in self.spec_directories:
            if not directory.is_dir():
                continue
            for path in sorted((*directory.rglob("*.yaml"), *directory.rglob("*.yml"))):
                if _uses_an_asset(path):
                    continue
                spec = load_asset_spec(path)
                if spec.name in found:
                    raise ValueError(f"Duplicate asset name {spec.name!r}: {found[spec.name]} and {path}")
                found[spec.name] = path
        return found

    def load(self, name: str) -> AssetSpec:
        available = self.available()
        try:
            return load_asset_spec(available[name])
        except KeyError as exc:
            choices = ", ".join(sorted(available)) or "<none>"
            raise KeyError(f"Unknown asset {name!r}; available: {choices}") from exc


def _uses_an_asset(path: Path) -> bool:
    """True for a dataset config kept next to its asset (``asset: <name>``, e.g. the NJ110 ladder rungs in
    ``comau_nj110/ladder/``): it names an asset, it is not one, so the registry skips it."""
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return isinstance(raw, dict) and isinstance(raw.get("asset"), str)


def expand_simple_xacro_text(xml_text: str) -> str:
    """Expand the arithmetic-only xacro subset used by the FMRR description.

    ``<xacro:property>`` declarations are evaluated into a numeric scope and
    every ``${...}`` occurrence replaced by its value, leaving plain URDF.
    Consumers that parse URDF with a real XML/URDF parser (Pinocchio, the
    MuJoCo and Newton importers) cannot do this themselves, while
    :func:`discover_urdf_joints` evaluates the same subset in place -- so
    without one shared expansion the Python asset layer and the simulators
    would disagree about the same file (R5_01 Sec 1.1).
    """
    text = re.sub(r"<\?xacro[^>]*\?>", "", xml_text)
    pattern = re.compile(r'<xacro:property\s+name\s*=\s*"([^"]+)"\s+value\s*=\s*"([^"]+)"\s*/?>')
    properties: dict[str, float] = {}
    for name, value in pattern.findall(text):
        properties[name] = _xacro_float(value, properties)
    text = pattern.sub("", text)
    return re.sub(r"\$\{([^}]+)\}", lambda match: f"{_xacro_float(match.group(1), properties):.12g}", text)


def lock_inactive_one_dof_joints(xml_text: str, active_joints: Iterable[str]) -> tuple[str, tuple[str, ...]]:
    """Rewrite every non-active, non-mimic 1-DoF joint to ``type="fixed"``.

    Returns ``(xml_text, locked_names)``.  An asset whose ``active_joints``
    already covers every 1-DoF joint is untouched, which is every asset in
    this repository except ``fmrr_tecnobody`` (its ``joint_yaw`` is a
    revolute joint the real platform's drives do not actuate).  Locking is
    the generic form of the reduced model ``identification.build_model``
    needs: Pinocchio's joint order must equal the active-joint order, and a
    torque-driven rollout that left an unactuated 1-DoF joint free would let
    it swing under gravity as an extra, uncommanded degree of freedom that no
    part of the identification contract describes (R5_01 Sec 1.2).

    ``<axis>``, ``<limit>`` and ``<dynamics>`` children are dropped with the
    joint type so that no importer keeps reading them; the joint's
    ``<origin>`` is what still matters and is preserved, which pins the
    locked joint at its zero position.
    """
    root = ET.fromstring(xml_text)
    keep = set(active_joints)
    locked: list[str] = []
    for joint in root.findall("joint"):
        name = joint.get("name")
        joint_type = joint.get("type")
        if not name or joint_type not in _ONE_DOF_TYPES or name in keep:
            continue
        if joint.find("mimic") is not None:
            continue
        joint.set("type", "fixed")
        for tag in ("axis", "limit", "dynamics", "mimic", "safety_controller", "calibration"):
            for child in joint.findall(tag):
                joint.remove(child)
        locked.append(name)
    if not locked:
        return xml_text, ()
    return ET.tostring(root, encoding="unicode"), tuple(locked)


def _optional_float(element: ET.Element | None, attr: str, properties: dict[str, float] | None = None) -> float | None:
    if element is None or element.get(attr) is None:
        return None
    return _xacro_float(element.get(attr), properties or {})  # type: ignore[arg-type]


def _required_string(data: dict[str, Any], key: str, source: Path) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key!r} must be a non-empty string: {source}")
    return value


def _float_tuple(value: Any, length: int, label: str, source: Path) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label} must have {length} numeric values: {source}")
    try:
        return tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain numeric values: {source}") from exc


def _resolve_mesh_path(urdf_path: Path, filename: str, package_roots: dict[str, str]) -> Path:
    """Resolve a portable URDF mesh reference without a ROS installation."""
    if filename.startswith("package://"):
        package_and_path = filename[len("package://"):]
        package, separator, relative = package_and_path.partition("/")
        if not separator or package not in package_roots:
            choices = ", ".join(sorted(package_roots)) or "<none>"
            raise ValueError(
                f"Cannot resolve mesh URI {filename!r}; available package_roots: {choices}"
            )
        return (urdf_path.parent / package_roots[package] / relative).resolve()
    path = Path(filename)
    if path.is_absolute():
        return path
    return (urdf_path.parent / path).resolve()


def _xacro_float(value: str, properties: dict[str, float]) -> float:
    """Evaluate the numeric subset used by the legacy platform xacro."""
    expression = value.strip()
    if expression.startswith("${") and expression.endswith("}"):
        expression = expression[2:-1]
    expression = re.sub(r"\$\{([^}]+)\}", r"\1", expression)
    try:
        return float(expression)
    except ValueError:
        scope = {"__builtins__": {}, "pi": math.pi, **properties}
        try:
            return float(eval(expression, scope, {}))  # noqa: S307 - restricted numeric scope
        except Exception as exc:
            raise ValueError(f"Invalid numeric URDF/xacro expression {value!r}") from exc

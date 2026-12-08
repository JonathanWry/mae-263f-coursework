"""
Small PPT animation generation script.
"""

from __future__ import annotations

import argparse
import posixpath
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


CONTENT_TYPES_NAMESPACE = (
    "http://schemas.openxmlformats.org/package/2006/content-types"
)


def _updated_content_types(xml_bytes: bytes) -> bytes:
    root = ET.fromstring(xml_bytes)
    default_tag = f"{{{CONTENT_TYPES_NAMESPACE}}}Default"
    if not any(
        child.tag == default_tag and child.attrib.get("Extension") == "gif"
        for child in root
    ):
        root.append(
            ET.Element(
                default_tag,
                {"Extension": "gif", "ContentType": "image/gif"},
            )
        )
    ET.register_namespace("", CONTENT_TYPES_NAMESPACE)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def embed_assets(
    deck_path: Path,
    discretization_path: Path,
    animation_path: Path,
) -> None:
    slide2_relationships = "ppt/slides/_rels/slide2.xml.rels"
    slide5_relationships = "ppt/slides/_rels/slide5.xml.rels"

    with zipfile.ZipFile(deck_path, "r") as source:
        slide2_rels = ET.fromstring(source.read(slide2_relationships))
        slide5_rels = ET.fromstring(source.read(slide5_relationships))

    relationship_namespace = (
        "http://schemas.openxmlformats.org/package/2006/relationships"
    )
    relationship_tag = f"{{{relationship_namespace}}}Relationship"

    def image_target(root: ET.Element) -> str:
        for relationship in root.findall(relationship_tag):
            if relationship.attrib.get("Type", "").endswith("/image"):
                return relationship.attrib["Target"]
        raise ValueError("Slide has no image relationship")

    slide2_target = image_target(slide2_rels)
    slide5_target = image_target(slide5_rels)
    slide5_gif_target = str(Path(slide5_target).with_suffix(".gif"))
    slide2_media = posixpath.normpath(
        posixpath.join("ppt/slides", slide2_target)
    )
    slide5_media = posixpath.normpath(
        posixpath.join("ppt/slides", slide5_target)
    )
    slide5_gif = posixpath.normpath(
        posixpath.join("ppt/slides", slide5_gif_target)
    )

    with tempfile.NamedTemporaryFile(
        suffix=".pptx",
        dir=deck_path.parent,
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        with zipfile.ZipFile(deck_path, "r") as source, zipfile.ZipFile(
            temporary_path,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as destination:
            for info in source.infolist():
                if info.filename in {
                    slide2_media,
                    slide5_media,
                    "ppt/media/image-2-1.png",
                    "ppt/media/image-5-1.gif",
                }:
                    continue
                data = source.read(info.filename)
                if info.filename == slide5_relationships:
                    data = data.replace(
                        slide5_target.encode("utf-8"),
                        slide5_gif_target.encode("utf-8"),
                    )
                elif info.filename == "[Content_Types].xml":
                    data = _updated_content_types(data)
                destination.writestr(info, data)

            destination.writestr(slide2_media, discretization_path.read_bytes())
            destination.writestr(slide5_gif, animation_path.read_bytes())

        temporary_path.replace(deck_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("discretization", type=Path)
    parser.add_argument("animation", type=Path)
    args = parser.parse_args()
    embed_assets(args.deck, args.discretization, args.animation)


if __name__ == "__main__":
    main()

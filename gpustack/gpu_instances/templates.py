import asyncio
import hashlib
import json
from typing import Any, Dict, FrozenSet, List, Union

import aiofiles
import yaml

from gpustack.utils.compat_importlib import pkg_resources
from gpustack.schemas.common import ItemList
from gpustack.schemas import GPUInstanceTemplate
from gpustack.schemas.gpu_instance_templates import GPUInstanceSpecTemplate
from sqlmodel.ext.asyncio.session import AsyncSession

# Canonical SHA-256 fingerprints of the current built-in templates shipped in
# gpu-instance-templates.yaml. Used at startup and in offline drift tests to
# identify unmodified built-in rows without storing schema-dependent hashes in DB.
BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS: Dict[str, str] = {
    "ubuntu-24-04": "f230bb76ea03a898c4edf2179d23ec94c149fc6540468ada22f15e7b0d13cce0",
    "ubuntu-22-04": "5df1f5bb2a5734d21da28c46673cb9b3d6b184ec2b7f105bb45bfe422c7f04e6",
    "pytorch-2-12-cuda-13-2": "ba503b7effa5cb125fe2ab4a5ea009059dfddf3d641644c2b47734c1b0d144e6",
    "pytorch-2-11-cuda-13-2": "70517513be6a35fc53887d88ba402c411e68e9caee120ab71efa3ac467faad24",
    "pytorch-2-10-cuda-13-0": "c2e16fb766382e5703f6eff4aea1b8d2aa2bad6d0d2fd702d51ae070962a3b24",
    "pytorch-2-9-cuda-13-0": "4f0adb52b38d41a19ff93a643673f522f2aedf1928a32f688ace7b8f6b46a62c",
    "pytorch-2-8-cuda-12-9": "b927e400e5960c3bc82d87a6a2b1df2c475a501b844cb7a7a5021a4e91862616",
    "pytorch-2-7-cuda-12-8": "2eaa6f90cc50f78708484354f16811816450c578d3b1951e31e67de1495608f1",
    "pytorch-2-6-cuda-12-6": "1c7b468bd0de5206ac3282ab90e26a19a3f35ffd513347deb7b8bf8acd58a721",
    "jupyter-lab-4-5-cuda-12-8": "a305992e3c8101401588272b35d625f253443b4b42faba069ceb08122980d5eb",
    "jupyter-lab-4-4-cuda-12-4": "e5bd81d53a5650fe7368c5c5ca087bdc379f852c38a2517170646f65e245e6a9",
    "pytorch-2-10-rocm-7-2": "2c29a6f419a1c1bea93f20ec68304fafa56b780517ce977316f4f7ef73e237b0",
    "pytorch-2-9-rocm-7-1": "0360770113bb2b18b796f174f4b43efad99be4d7a21de20147471bdb961f3e4e",
    "pytorch-2-8-rocm-7-1": "6e1ce646d2ec169e1a1d5eb0607ca8f5ece41d803970f829c142512cdd158cc1",
    "pytorch-2-7-rocm-7-0": "b443bdc68068033c73893c907869ed1e699feb7e884753dc5c771a2bc50c8b8e",
    "pytorch-2-6-rocm-6-4": "f2845cea938933c5ceff86f7e669d0d46cfd3982ca1cce1ddf6be9ea3ad0d9e6",
    "ubuntu-22-04-cann-9-1-0-beta3-a3": "a03134d8d13fb61a1fb30fdf51f38b073acb957669b52993bd7837166502f985",
    "ubuntu-22-04-cann-9-1-0-beta3-910b": "3974980d88a27aa77823afeeed27617b57fda45cd829825062c6a11f783fdf6e",
    "ubuntu-22-04-cann-9-1-0-beta3-310p": "477f1dc5d19bdeca3d8a0d7b32fb1e1b4c8f9dd8327dac2ce022dc0fcac652ca",
    "ubuntu-22-04-cann-8-5-0-a3": "91a1a25a5c4fdfcf9d852da8a79d0d869e07444c1fd7cafd5dcb1bbc89c7c691",
    "ubuntu-22-04-cann-8-5-0-910b": "6bacfdedb1aeed4a5b519eb3517bfa4d5a169e82553b9c59c650175048f98a63",
    "ubuntu-22-04-cann-8-5-0-310p": "e9a1089cea7f2e5226b9537894f5d20c2309a5706c87bb40a5687d7007cf9e3c",
}

# Canonical SHA-256 fingerprints of historical unmodified built-in templates
# from earlier releases, including retired entries removed from YAML. Keeping
# superseded hashes in code keeps rolling upgrades safe without DB migrations.
BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS: Dict[str, FrozenSet[str]] = {
    "jupyter-lab-4-4-cuda-12-4": frozenset(
        {
            "87fc9f415446c01295e30afa50effe06b73888acd01f755fde51f0b839ff4170",
            "d0a81f0378c1ebd0f49bd998d02a85119be049fe950a5f288f520923ac75d24e",
        }
    ),
    "jupyter-lab-4-5-cuda-12-8": frozenset(
        {
            "2e774c6ac9f7ecb06a46c472df43db1807717b4acd9a44aabaff1146623e008f",
            "69b20a2b8edc70c3af0ae4b21fc272e8911c2ad556093ed8473ddb9cb45e8394",
        }
    ),
    "pytorch-2-10-cuda-13-0": frozenset(
        {
            "bffce363a6207cfb8de627a21c01142c68c9d6dedb781d7ab43664d8401b7c02",
        }
    ),
    "pytorch-2-10-rocm-7-2": frozenset(
        {
            "f63b6f1d4424f55c98bb2d02589ce08c577ccccdea038ceb2035088ba8f7b1fb",
        }
    ),
    "pytorch-2-11-cuda-13-2": frozenset(
        {
            "0a9dc75efd71a0475a38296eca2e8e9fb3c0638bdc5852e75f6cd3794ff82cc2",
        }
    ),
    "pytorch-2-12-cuda-13-2": frozenset(
        {
            "d56c4610ef4e8e4bc824d6cb9984a55cb626e57183abed0cf9d75fb148226357",
        }
    ),
    "pytorch-2-6-cuda-12-6": frozenset(
        {
            "30beedd39aba67c20585212e048d47c42efcbb663d8d988dd899c22359124e9e",
        }
    ),
    "pytorch-2-6-rocm-6-4": frozenset(
        {
            "d756a8da85d4aab1d0ec864bac6d1891358280a3c3bad92d52bec060c92448f5",
        }
    ),
    "pytorch-2-7-cuda-12-8": frozenset(
        {
            "4f653ca8bcd210fa1e37a758231fe24f3b9930dd0854a0784bb76bd79b56edc2",
        }
    ),
    "pytorch-2-7-rocm-7-0": frozenset(
        {
            "63ae09c10572729223e64dfd69bf31059be3ddd16e7e86fabfa1c847b3342c02",
        }
    ),
    "pytorch-2-8-cuda-12-9": frozenset(
        {
            "bce5c3c787caed04d0c799b8e3ccb503aefb68cdabe68afef236fc9358566444",
        }
    ),
    "pytorch-2-8-rocm-7-1": frozenset(
        {
            "44b407b35fbfb45c33118b021f4366e9770b5306f382000b9e404601668c7b8c",
        }
    ),
    "pytorch-2-9-cuda-13-0": frozenset(
        {
            "84c1e23f7b11a16685be5552a8b387024c842965baaf1e292a9f1cdd209b7065",
        }
    ),
    "pytorch-2-9-rocm-7-1": frozenset(
        {
            "7e9f1247b60190b0a300e14e04f94c0ae9af241c4182f891efd26c73a05dc678",
        }
    ),
    "ubuntu-22-04": frozenset(
        {
            "8bc236798dc37f2d60d323467cb961728f3d04aee85d2d2cd53a94ace84d6185",
        }
    ),
    "ubuntu-22-04-cann-8-5-0-310p": frozenset(
        {
            "32c75e00b606ebcb9a6f2de852b3692b2748ea38c4787ce3b74fb57d9e464996",
        }
    ),
    "ubuntu-22-04-cann-8-5-0-910b": frozenset(
        {
            "ae00f560a5d6b8c2d9482d22c94804ea8cf5edfcf29479d39eb216f27a027634",
        }
    ),
    "ubuntu-22-04-cann-8-5-0-a3": frozenset(
        {
            "f1e98d9993e644bd19455be4e876fd81da5ea603583cf02668882fd939d52ece",
        }
    ),
    "ubuntu-22-04-cann-9-0-0-310p": frozenset(
        {
            "662eebabfb70a16244aa7f8fdcb688041d7d9d0e5dae65478d35e106247d2a05",
        }
    ),
    "ubuntu-22-04-cann-9-0-0-910b": frozenset(
        {
            "0e87d9cc03ac4764b4e601838070c41b349797ba9e1ea0c596ed76d0766dfb39",
        }
    ),
    "ubuntu-22-04-cann-9-0-0-a3": frozenset(
        {
            "f1861d6913c0f72ef7b830671571b93106c858ea067b69eac1a3e104c757ea11",
        }
    ),
    "ubuntu-22-04-cann-9-1-0-beta3-310p": frozenset(
        {
            "496306b01c1533a20dd12078bf372a3823bdd4912afd87fa8a027dcfa0bdeb2e",
        }
    ),
    "ubuntu-22-04-cann-9-1-0-beta3-910b": frozenset(
        {
            "9c65a5a2b76027e5c092f9ccb62f0975f99113f709fa7efffc4361c5ac7ae3fd",
        }
    ),
    "ubuntu-22-04-cann-9-1-0-beta3-a3": frozenset(
        {
            "ea3bc222cc641dfae8b0d8d8b76158aed33cf6d6b39e16c28fba29b3fda33d5e",
        }
    ),
    "ubuntu-24-04": frozenset(
        {
            "feedb55d73d5a717735b7c972cf66e473811f43d646161fbec9121d4c39e9cd2",
        }
    ),
}


def normalize_template_spec(
    spec: Union[GPUInstanceSpecTemplate, Dict[str, Any]],
) -> GPUInstanceSpecTemplate:
    """Normalize a raw dict or schema instance into ``GPUInstanceSpecTemplate``.

    Args:
        spec: Spec payload as a validated ``GPUInstanceSpecTemplate`` or raw dict.

    Returns:
        A validated ``GPUInstanceSpecTemplate`` instance.
    """
    if isinstance(spec, GPUInstanceSpecTemplate):
        return spec
    return GPUInstanceSpecTemplate.model_validate(spec)


def compute_template_fingerprint(template: GPUInstanceTemplate) -> str:
    """Compute a canonical SHA-256 fingerprint over admin-editable template fields.

    Strips ``None`` and schema-default values while preserving list ordering so
    YAML-loaded dicts and DB-hydrated rows across schema versions hash identically.

    Args:
        template: The ``GPUInstanceTemplate`` instance to fingerprint.

    Returns:
        A 64-character lowercase hexadecimal SHA-256 digest.
    """
    validated_spec = normalize_template_spec(template.spec)
    manufacturer = (
        template.manufacturer.value
        if hasattr(template.manufacturer, "value")
        else template.manufacturer
    )
    payload = {
        "display_name": template.display_name,
        "description": template.description,
        "manufacturer": manufacturer,
        "spec": validated_spec.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=True,
            exclude_defaults=True,
        ),
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


async def get_builtin_templates() -> List[GPUInstanceTemplate]:
    """
    Retrieves the list of built-in GPU instance templates from a YAML file.
    """

    assets_dir = pkg_resources.files("gpustack.assets")
    file_path = assets_dir.joinpath("gpu-instance-templates.yaml")

    async with aiofiles.open(str(file_path), "r") as f:
        content = await f.read()

    data = await asyncio.to_thread(yaml.safe_load, content)
    page = ItemList[GPUInstanceTemplate](**data)
    return page.items


async def sync_builtin_templates_to_db(session: AsyncSession):
    """
    Syncs the built-in GPU instance templates to the database.

    Only creates templates that do not already exist in the database,
    ensuring that built-in templates are always available without overwriting any user-defined templates.
    """

    templates = await get_builtin_templates()
    for template in reversed(templates):
        # Skip templates without a name.
        if not template.name:
            continue

        existed = await GPUInstanceTemplate.exist_by_fields(
            session=session,
            fields={
                "owner_principal_id": None,
                "name": template.name,
            },
        )
        if existed:
            continue

        # Ensure the owner_principal_id is set to None for built-in templates.
        template.owner_principal_id = None
        await GPUInstanceTemplate.create(
            session=session,
            source=template,
        )

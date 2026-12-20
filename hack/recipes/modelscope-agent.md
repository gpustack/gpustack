Map Hugging Face repositories to their copies on ModelScope.

The repositories listed at the end are ones `hack/import_recipes.py` found no
ModelScope copy of: neither the same id nor a repository of the same name. For
each one:

1. Search ModelScope (https://modelscope.cn/models, or its API:
   `PUT https://modelscope.cn/api/v1/dolphin/models` with a JSON body
   `{"PageSize": 50, "PageNumber": 1, "SortBy": "Default", "Target": "",
   "SingleCriterion": [], "Name": "<words from the name>"}`). A copy may differ
   in letter case or punctuation, or be published under the organization's
   Chinese brand (zai-org as ZhipuAI, for one).
2. Take the copy the model's own publisher, or ModelScope's official mirror,
   put up; among several, the most downloaded. A fine-tune, a quantization of
   a different precision or a GGUF conversion is not a copy.
3. Under `models:` in `hack/recipes/modelscope.yaml`, add
   `<huggingface id>: <modelscope id>`, or `<huggingface id>: null` when
   ModelScope has no copy. Where an organization publishes all its models under
   another name, add it under `organizations:` instead.

Edit nothing else, and keep the file's comments. The importer checks every id
you write against ModelScope and rejects one that does not exist.

Repositories:

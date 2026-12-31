# Rerank Playground

The Rerank Playground allows you to test reranker models that reorder multiple documents—text, images, or mixed text and images—based on their relevance to a query. Experiment with various inputs, customize parameters, and review code examples for API integration.

## Add Text

Add multiple text entries to the document for reranking.

## Image Input

For multimodal reranker models, you can attach up to one image to the query and to each document by uploading a file, pasting from the clipboard, or entering an image URL (`PNG`, `JPG`, `JPEG`, or `WEBP`, up to `1 MB`).

When images are included, the Playground sends the multimodal payload format described in [Multimodal Rerank](../../integrations/inference-apis.md#multimodal-rerank) (requires vLLM `>= 0.16.0`, or SGLang through the GPUStack gateway).

## Batch Input Text

Enable `Batch Input Mode` to split multi-line text into separate entries based on line breaks. This is useful for processing multiple text snippets efficiently.

## Clear

Click the `Clear` button to reset the document and query results.

## Query

Input a query and click the `Submit` button to get a ranked list of texts based on their relevance to the query.

![rerank](../../assets/playground/reranker.png)

## Select Model

Select an available reranker model in GPUStack by clicking the model dropdown at the top-right corner of the playground UI.

## Customize Parameters

In the parameter section, set `Top N` to specify the number of matching texts to retrieve.

## View Code

After experimenting with the input text and query, click the `View Code` button to see how to call the API with the same input. Code examples are provided in `curl`, `Python`, and `Node.js`.

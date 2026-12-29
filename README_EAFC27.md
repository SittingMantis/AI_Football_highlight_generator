# EA FC 27 documentation

The [main README](README.md) contains the Windows setup, the desktop workflow, the configuration reference and the development instructions.

## Optional providers

The default desktop workflow uses local Ollama. Claude is available with an Anthropic API key, which can be set in the local `.env` file. It receives sampled images and may incur API charges.

ChatGPT sign-in is currently a research item. The official integration has separate requirements for local OAuth, credentials, eligible plans and Responses API requests. See [OpenAI's Sign in with ChatGPT guide](https://developers.openai.com/siwc/token-sharing-open-source/sign-in) and the [integration walkthrough](https://developers.openai.com/cookbook/articles/sign-in-with-chatgpt).

# AI Tagging: Enhance Your Local Content Organization

This project is dedicated to creating and running AI models that can automatically select appropriate tags for images and videos (including at specific timestamps). Having this tag data for images and videos can provide invaluable information to help manage content and find content without spending manual time hunting for the right videos or images.

## Key Benefits of AI Tagging

The AI models available here are state-of-the-art, boasting far higher accuracy than any other similar AI models found on the internet. You don't have to just take my word for it either, feel free to check out the numbers and [see how large of a difference it is](https://github.com/skier233/media_ai_model_server/wiki/AI-model-accuracy-comparison-with-other-available-models) These models provide data that can be useful in many ways:

* **Precision Time-Based Tagging**
  - The AI delivers highly accurate time-based tags, making it easy for you to search and find specific content within a video without having to watch the entire video to locate the interesting parts.

* **Enhanced Searchability**
  - By generating detailed tags, the AI helps you quickly locate desired images and videos, saving you time in finding that right video.

* **Improved Content Management**
  - Using the AI results, you can better organize your content library, easily categorize content, delete unwanted content, and find what you want when you want it.

* **Future Content Recommendations**
  - As these AI models progress and more models are released covering additional tags, the data will be useful for content recommendation systems. These will allow you to find new content that aligns with your interests based on what you already like.

## Available Tags
The main difference between the free model and the SubscribeStar models is the number of supported tags. See the supported tags of the free and SubscribeStar models below along with a rough plan for future tags that will be added in the future:

Current total supported tags: **151**
- [List of Currently Supported Tags](https://docs.google.com/spreadsheets/d/1MbULbXaUMjvuGo066SuPaJVjBSSA57jhS3DAtvWNpwI/edit?usp=sharing)
- [*Rough Draft* List of Future Tags](https://docs.google.com/spreadsheets/d/13dFiZDMqpoaeOWo-M4LBweOAwkcmetgzYHMdqGIK328/edit?usp=sharing)

## Limitations

Before becoming a patron or installing the free model, please be aware of the following limitations:

- **Usage Restrictions**: This code and associated models can only be used for personal local use as per the license. For any for-profit use cases or use cases that require online deployment, [please contact](https://discord.gg/EvYbZBf) me for licensing options.

- **Hardware Requirements**: NVIDIA GPUs are fully supported. Any NVIDIA GPUs older than the NVIDIA 1080 will likely not work. AMD, Intel, and MacOS are supported in Beta. These configurations have limited users so far and may encounter issues

- **Performance on CPU**: While CPU is supported, it will be much slower compared to running on a GPU.

- **Fatal CUDA errors**: An illegal memory access, device assertion, or fatal launch error makes the process unhealthy. Pending work fails and HTTP requests, including health checks, return 503 with `restart_required: true` until the server process is restarted. An ordinary out-of-memory error does not trigger this state. For diagnosis, set `CUDA_LAUNCH_BLOCKING=1` and `TORCH_SHOW_CPP_STACKTRACES=1` before starting Python; synchronous GPU launches can reduce throughput.

- **GPU preprocessing memory**: VRAM budgeting uses the pipeline's actual GPU tensor sizes and precision, including queued video frames, staging buffers, and worker concurrency. Auto video backlogs reserve their maximum bound before the source dimensions are known. GPU preprocessing specs need a fixed size or `max_long_edge`, and GPU image preprocessing needs a positive `max_pending_images`. Image slots stay occupied until downstream processing finishes. CPU-only preprocessing does not reserve GPU backlog storage.

- **Complexity and Support**: Running machine learning models is complex and requires precise conditions to work smoothly. Although I have worked to make the installation process and AI model predictions as user-friendly as possible, due to the variability in hardware and software environments, there might be issues. I will do my best to help resolve any issues, but I cannot guarantee that the models will run on every computer.

- **Model Access**: The most capable models are for paid patrons only because this project takes an enormous amount of time, and SubscribeStar funds future development. There is a free model available with less tags for users that may not care about all the tags or want to try the AI before considering becoming a patron.

## Free Open Source vs Paid Models

This project includes both a free open source AI model as well as several paid SubscribeStar only models. The free AI model supports [10 tags](https://docs.google.com/spreadsheets/d/1MbULbXaUMjvuGo066SuPaJVjBSSA57jhS3DAtvWNpwI/edit?usp=sharing) compared to the [151 overall](https://docs.google.com/spreadsheets/d/1MbULbXaUMjvuGo066SuPaJVjBSSA57jhS3DAtvWNpwI/edit?usp=sharing) in the SubscribeStar models. The paid version also includes different model variations that have different tradeoffs between accuracy and speed as well as more AI models for additional tag categories. You can see the list of currently available models here:

[AI Model List](https://github.com/skier233/nsfw_ai_model_server/wiki/AI-Models)

[Get Access to SubscribeStar Models](https://subscribestar.adult/skier)

## Get Started

To see the benefits of AI Tagging for yourself, feel free to join as a Patron Member or try the free AI model:

[Quickstart Guide](https://github.com/skier233/nsfw_ai_model_server/wiki/NSFW-AI-Tagging-Quickstart-Guide)

## API

To analyze images without a shared filesystem, see the [image upload API](docs/image-upload-api.md).

## Support

If you have any questions, run into issues when installing, or have ideas for the future or just want to chat about the project, feel free to join my [discord server](https://discord.gg/EvYbZBf) and I'd be happy to chat!

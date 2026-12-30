# From a model link to an iPhone app

On a Mac, from a clone of this package:

```sh
swift run litert-app litert-community/MODNet-LiteRT ~/Desktop/Matte
```

Open `~/Desktop/Matte/Matte.xcodeproj`, choose your team and a bundle identifier of your own in Signing & Capabilities, and press Run. You need an iPhone with iOS 18 or later. The app downloads the model on its first start and keeps it.

The folder has to be new or empty, and its name becomes the name of the app. Nothing has to be generated again later: change the calculation in `Model.swift` and the screen in `ContentView.swift`.

## Links to try

The apps for these pages ran on an iPhone 18 Pro:

| Page | The app |
|---|---|
| [MI-GAN-512-Places2-LiteRT](https://huggingface.co/litert-community/MI-GAN-512-Places2-LiteRT) | rub something out of a photo |
| [MODNet-LiteRT](https://huggingface.co/litert-community/MODNet-LiteRT) | cut a person out |
| [yolox-s-litert](https://huggingface.co/litert-community/yolox-s-litert) | a box and a name around each thing |
| [real-esrgan-x4v3-litert](https://huggingface.co/litert-community/real-esrgan-x4v3-litert) | a small photo four times as large (a larger one is first reduced to 512 pixels) |
| [efficientnet_b0](https://huggingface.co/litert-community/efficientnet_b0) | the name of what is in the photo |
| [Qwen3-0.6B](https://huggingface.co/litert-community/Qwen3-0.6B) | a chat |

The code for these ran on a Mac:

| Page | The app |
|---|---|
| [RTMPose-s-LiteRT](https://huggingface.co/litert-community/RTMPose-s-LiteRT), [RTMPose-Hand-LiteRT](https://huggingface.co/litert-community/RTMPose-Hand-LiteRT) | the joints of a body or a hand |
| [MediaPipe-ImageSegmenter-DeepLab-V3](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-DeepLab-V3) | the parts of a picture in colors |
| [NAFNet-GoPro-width32-LiteRT](https://huggingface.co/litert-community/NAFNet-GoPro-width32-LiteRT) | a blurred photo made sharp |
| [U2Net-Portrait-Sketch-LiteRT](https://huggingface.co/litert-community/U2Net-Portrait-Sketch-LiteRT) | a portrait as a pencil drawing |

## Which model it takes

```sh
swift run litert-app https://huggingface.co/litert-community/Qwen3-0.6B ~/Desktop/Talk
swift run litert-app litert-community/efficientnet_b0 ~/Desktop/Objects --file efficientnet_b0_int8_channelwise.tflite
swift run litert-app ./depth.tflite ~/Desktop/Depth
```

Pass the name of a public Hugging Face model, the link of its page or of one file, or a file on your Mac. When a page has several files, the command leaves out the ones built for one chip or for the web and looks first at files named like the page. Of those it takes a half-precision GPU file, or else the smallest one. For a chat model that this package knows by name, it takes the file that was checked on an iPhone. It prints the others with their sizes, and `--file` picks one of them.

| Option | What it does |
|---|---|
| `--file NAME` | takes this file of the page |
| `--bundle` | puts the model into the app instead of downloading it. A local file always goes into the app |
| `--no-check` | does not run the model on the Mac. The app then uses the CPU |
| `--package PATH` | uses your local copy of this package |

## What to look at in the code

For a `.tflite` model, the command first reads the names, shapes and types of the inputs and outputs, before it downloads any weights. The range of the pixels comes from the model file or from the text of the page. A comment in `Model.swift` lists what it read. If something is stated nowhere, a second comment says what it guessed and what to try when the result looks wrong.

On a Mac it then runs the model once, on the GPU and on the CPU. The app gets the GPU setting only if both answers agree. A phone can still behave differently, so compare a few of your own photos.

Three kinds of model do not get a finished screen:

- A model with fixed input and output sizes that fits none of the [finished screens](../README.md#from-a-model-link-to-an-iphone-app), such as a detector that is not YOLOX and does not give finished boxes, gets a typed Swift function, and an app that calls it once with zeros and shows the shapes and the time. Put your own data into `runExample()`.
- A model whose input or output size is not fixed is refused. Export it with fixed sizes.
- Speech models in a `.litertlm` file need their own engine. For recordings, use [`LiteRTAudio`](../README.md#transcribe-a-recording).

The README of the new project names the licence of the model, or says that the page states none. Read the licence before you give the app to others.

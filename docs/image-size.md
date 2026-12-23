# Every model gets the digits at 280 x 280

**One size, for every model, in all our MNIST work.** An MNIST digit is 28 x 28 pixels. RUSH sends it ten times as wide and high. The project owner set this on 23 December 2026 after a one-time check on training digits. It is not a setting, and no model gets a size of its own.

**The dataset stays the standard MNIST.** The image files are 28 x 28 pixels as always. A digit is enlarged only while a request is built: the same picture, nothing cropped, nothing added, the same label. Photos keep their own size, at most 1,024 pixels on the longest side.

## Why a digit has to be larger

A vision model does not read pixels. It cuts a picture into blocks and gets about one token per block. At 28 pixels, two of our models get the whole digit as one single block. Input tokens for one digit, without the text around it:

| Model | Job in RUSH | How a picture is counted | Digit, 28 px | Digit, 280 px | Photo, 1,024 px |
| --- | --- | --- | ---: | ---: | ---: |
| Claude Haiku 5.5 | Judge | 1 per block of 28 x 28 pixels, plus about 4 per picture | 1 | **100** | 1,369 |
| GPT-6 Luna | Judge | 1.2 per block of 32 x 32 pixels, rounded up | 2 | **98** | 1,229 |
| Gemini 3.5 Flash-Lite | Judge | Fixed, whatever the size | 1,089 | **1,089** | 1,089 |
| Luna through the Decisions API | Reads trees | 1 per block of 32 x 32 pixels | 1 | **81** | 1,024 |
| Gemini Decision 2 | Reads trees | Fixed, whatever the size | about 1,089 | **about 1,089** | about 1,089 |
| GPT-6.3 Astra | Writes the rules | As Luna | 2 | **98** | 1,229 |

The enlargement costs about one cent per 1,000 digits.

## What the size does to the answers

![Right answers by picture size, one panel per model](image-size.svg)

Right answers of 1,920 training digits with the simple question, "Review the image and return the digit in the image (0–9)." Two numbers are two readings or more. An empty field was not tested.

| Model | 28 px | 56 px | 112 px | 224 px | **280 px** | 448 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | 1,623 to 1,646 | 1,805 | 1,801 | 1,792 to 1,802 | **1,800, 1,807** | 1,801 |
| GPT-6 Luna | 1,867 | 1,852 | 1,832 | 1,820 | **1,798, 1,783** | |
| Gemini 3.5 Flash-Lite | 1,821, 1,825 | 1,837 | 1,837 | 1,818 | **1,821** | 1,822 |
| Luna through the Decisions API | 1,690 | 1,847 | 1,801 | 1,789 | **1,758** | |
| Gemini Decision 2 | 1,810 | | | 1,824 | **1,816** | |
| All five together, of 9,600 | 8,811 | | | 9,043 | **8,993** | |

The same digits at 28 and at 280 pixels, one reading each:

| Model | Right only at 280 px | Right only at 28 px | p |
| --- | ---: | ---: | ---: |
| Claude Haiku 5.5 | 203 | 26 | < 0.001 |
| GPT-6 Luna | 24 | 93 | < 0.001 |
| Gemini 3.5 Flash-Lite | 44 | 44 | 1.0 |
| Luna through the Decisions API | 149 | 81 | < 0.001 |
| Gemini Decision 2 | 30 | 24 | 0.50 |
| All five together | 450 | 268 | |

- **Better in total.** The five models together go from 91.8% to 93.7% right. Haiku, which learns in our growth runs, goes from 85% to 94%.
- **What it costs.** Luna is the exception. As a judge it reads the original size best, with 97% right, and gets 93% to 94% at 280 pixels. Through the Decisions API it is best at 56 pixels, with 96%, and gets 92%. We accept that for one rule that holds everywhere.
- **224 pixels gives almost the same.** It has 50 more right answers of 9,600, most of them from Luna.
- **The model that writes our rules does not mind.** GPT-6.3 Astra read the 395 of these digits that Luna is unsure about. It got 370, 373, 370 and 372 right at 28, 56, 112 and 224 pixels.

### A rule in the prompt needs the larger size

The simple question hides the worst fault. With one learned rule in the prompt, Haiku gave some digits the answer of the digit before, for a whole stretch of a request:

| Haiku, ten digits per request, with a rule | 28 px | 56 px | 224 px | **280 px** |
| --- | ---: | ---: | ---: | ---: |
| Requests with answers shifted by one digit | 19 to 56 of 174 | 58 of 192 | 0 to 2 of 175 | **0 and 1 of 192** |

At 56 pixels the same rule cost 218 of 1,805 right answers. At 280 pixels, three readings with a rule gave 1,820, 1,824 and 1,827 right. The first digits study was [stopped and started again](../EXPERIMENTS.md#digit-size-test--22-december-2026) because of this fault.

### A tree's questions need it too

Luna through the Decisions API answered a question that a tree had learned, "Does the lower half of the digit contain a closed loop enclosing a patch of black background, even if the patch is tiny?", for 200 eights and 200 nines. It said yes to this many:

| Size | Eights, where yes is right | Nines, where no is right |
| --- | ---: | ---: |
| 56 px | 75 | 4 |
| 224 px | 175 | 2 |
| **280 px** | **182** | **3** |

So the size that is best for the simple question is not enough for a question about one stroke. Gemini Decision 2 gets 191 or 192 of the eights right at every size.

## Where it is in the code

`DIGIT_PX` and `DIGIT_SENT_PX` in [`image_prep.py`](../pipeline/labeling/image_prep.py), which every client and the drafters use. A picture of exactly 28 x 28 pixels is sent at 280 x 280. The record of each vote keeps the size that was sent (`prepared_image_width`).

**Do not pool scores of different sizes.** Scores until 22 December 2026 are for 28 pixels. The first two growth rounds on 23 December (`mnist-growth` and `mnist-growth-2`) had Haiku at 224 pixels and the other judges at 28. Everything after that is at 280, and always says so.

## How each provider counts

- **Claude:** one token per block of 28 x 28 pixels, `⌈width / 28⌉ × ⌈height / 28⌉`. The [vision guide](https://platform.claude.com/docs/en/build-with-claude/vision) warns that Claude "might hallucinate or make mistakes when interpreting low-quality, rotated, or very small images under 200 pixels".
- **OpenAI:** blocks of 32 x 32 pixels, `⌈width / 32⌉ × ⌈height / 32⌉`, times 1.2 for the GPT-6 models we use as judges and as writer. Resizing works ["without enlarging smaller images"](https://developers.openai.com/api/docs/guides/images-vision). The guide does not list Luna by name and says nothing about the Decisions API.
- **Gemini:** a token budget per picture, whatever its size. The [default for images](https://ai.google.dev/gemini-api/docs/media-resolution) is about 1,120 tokens, and we are billed 1,089 for a digit and for a photo.
- **How we counted.** For the judges and Astra, the providers' own free token count of a request with ten pictures, minus the same request without them. It fits the bills of real requests. For the Decisions models, the bills of the same picture in different sizes. The numbers for 280 pixels follow from the formulas.

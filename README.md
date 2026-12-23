# COVID-19 from chest X-rays: a 2020 deep-learning project, re-examined

[![CI](https://github.com/piotr-druzdzel/Deep-Learning-CNN-COVID-19/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Deep-Learning-CNN-COVID-19/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)

In June 2020, in the first months of the pandemic, I trained a convolutional network to tell COVID-19 from healthy lungs on chest X-rays. It reached **98% accuracy**. The trained network has been in this repository ever since.

In 2026 I asked that same network about 11,000 X-rays from seven open collections. It says that **92% of healthy American adults, X-rayed years before the pandemic, have COVID-19.**

This repository is the investigation: what the network learnt instead of the disease, how to prove it, why more data does not fix it, and what an honest model can and cannot do.

![Bar chart: share of X-rays that the 2020 network calls COVID-19. Healthy children 2%, children with pneumonia 11%, healthy adults from the USA 92%, adults without COVID-19 in Granada 88%, adults with COVID-19 in Granada 96%.](images/called-covid.png)

## In short

- **The 2020 network learnt to tell children from adults.** Every healthy person in its training data was a child from one hospital in Guangzhou. Its COVID-19 patients were adults from other hospitals around the world. It still scores 98.7% on a test built that way, and 54% in a hospital where both groups are adults.
- **It never needed the lungs.** Retrained with the lungs blacked out, the same network scores 95.9% instead of 96.7%. A logistic regression on six numbers about the file (width, height, shape, brightness, contrast, colour) scores 98.0%.
- **The 2020 notebook measured itself wrongly, twice**, in opposite directions: its test set also decided when training stopped, and its final confusion matrix compared shuffled predictions with unshuffled labels.
- **More data does not fix it.** Three times as many images from five collections, no children's hospital among them, and a modern pretrained network: it finds 91% of the COVID-19 patients in its own test set, and 42% in a hospital it has never seen.
- **An honest model is modest.** Trained and tested inside one hospital, on one machine, a network gets 74% right. It finds 97% of the severe cases and 31% of the patients whose X-ray still looks normal. Even there, the border of the image alone is good for 65%.

Everything here can be reproduced with four commands, from open data that needs no account. Nothing in this repository is a medical device.

## Contents

1. [June 2020](#june-2020)
2. [Finding 1: the network separates children from adults](#finding-1-the-network-separates-children-from-adults)
3. [Finding 2: it never needed the lungs](#finding-2-it-never-needed-the-lungs)
4. [Finding 3: the 2020 notebook measured itself wrongly, twice](#finding-3-the-2020-notebook-measured-itself-wrongly-twice)
5. [Finding 4: more data does not fix it](#finding-4-more-data-does-not-fix-it)
6. [Finding 5: what an honest model can do](#finding-5-what-an-honest-model-can-do)
7. [Where the networks look](#where-the-networks-look)
8. [All results](#all-results)
9. [What I would tell myself in 2020](#what-i-would-tell-myself-in-2020)
10. [The data](#the-data)
11. [Run it yourself](#run-it-yourself)
12. [What changed in the code](#what-changed-in-the-code)
13. [Limits](#limits)
14. [References](#references)

## June 2020

The original project is kept as it was, in [legacy/2020](legacy/2020): the [notebook](legacy/2020/Convolutional_Neural_Network_X-Ray-COVID-19.ipynb), the training logs and the trained network.

- **Data:** a Kaggle collection, "CoronaHack". Healthy lungs: 1,576 X-rays. COVID-19: 58 at first, 346 after I added more.
- **Network:** three convolution layers and one dense layer, written from scratch in Keras, 4.8 million weights, 150 x 150 pixel inputs.
- **Training:** two hours on a CPU.
- **Result:** validation accuracy of about 98%, and 99% at its best.

![Line chart of the 2020 training log over 65 epochs: training accuracy rises above 97% within ten epochs, validation accuracy moves between 93% and 99%.](images/history-2020.png)

At the time this looked like a success. Many papers published in those months report the same numbers on the same kind of data. A systematic review of 62 such studies later concluded that none of the models was fit for clinical use, because of flaws in method and biases in the data ([Roberts et al., 2021](#references)).

## Finding 1: the network separates children from adults

The saved network of June 2020 was written with Keras 2.3. I rebuilt it layer for layer in PyTorch, loaded the original weights, and checked the port against Keras on the same inputs (the outputs agree to four decimal places). Then I asked it about every X-ray in seven open collections.

| The 2020 network is shown | X-rays | It calls COVID-19 |
|:---|---:|---:|
| Healthy children, Guangzhou (its own test set) | 231 | 2% |
| Children with bacterial or viral pneumonia, Guangzhou | 4,245 | 11% |
| **Healthy adults, USA, X-rayed between 1992 and 2015** | 3,000 | **92%** |
| Adults with other chest findings, USA, 1992 to 2015 | 1,500 | 95% |
| Adults with another pneumonia (SARS, MERS, bacterial, fungal) | 198 | 88% |
| **Adults without COVID-19, Granada** | 426 | **88%** |
| Adults with COVID-19 (positive RT-PCR), Granada | 426 | 96% |
| Adults with COVID-19, world-wide | 467 | 99% |

Children are healthy, even with pneumonia. Adults have COVID-19, even years before the virus existed. The network is also 99.9% sure that a completely black image shows COVID-19.

The reason is in the data, and it was there in 2020 for anyone who read the description of the collection. The healthy X-rays came from a study of children aged one to five at one hospital in Guangzhou ([Kermany et al., 2018](#references)). The COVID-19 X-rays came from papers and radiology websites around the world ([Cohen et al., 2020](#references)); where the age is recorded, the youngest patient is 20 and the median age is 60. Anything that separates the two groups separates the two labels: the size of the rib cage, the position of the arms, the cropping, the contrast, the letters burnt into the corners.

![Five X-rays side by side: a healthy child from Guangzhou, a healthy adult from the NIH collection, and adults with COVID-19 from the Cohen collection, Hannover and Granada. They differ visibly in anatomy, contrast, cropping and hospital equipment.](images/samples.png)

Measured the way I measured in 2020, the network still looks excellent. Measured on adults only, it falls apart:

| Test | Accuracy | COVID-19 found | Others cleared | AUC |
|:---|---:|---:|---:|---:|
| As in 2020: healthy children against adults with COVID-19 | 98.7% | 99.1% | 97.8% | 0.997 |
| Healthy adults (USA) against adults with COVID-19 | 19.8% | 99.1% | 7.5% | 0.68 |
| Granada: adults without COVID-19 against adults with it | 54.1% | 96.0% | 12.2% | 0.65 |

This is a known failure with a name, *shortcut learning* ([Geirhos et al., 2020](#references)), and it was shown for COVID-19 X-rays specifically by [DeGrave et al. (2021)](#references). Open COVID-19 data invites it, because almost every collection holds one class only:

![Bar chart of X-rays with and without COVID-19 in each of seven collections. Guangzhou and NIH hold none with COVID-19, Hannover holds only COVID-19, Granada holds 426 of each.](images/sources.png)

## Finding 2: it never needed the lungs

A wrong answer on new data shows that something is off. It does not show what the network used instead. For that I trained the 2020 network again, from scratch, on the same kind of data, three times: on whole X-rays, on X-rays with the middle blacked out, and on X-rays with the border blacked out. This test follows [Maguolo and Nanni (2021)](#references).

![Two X-rays, a child and an adult, each shown whole, with the lungs blacked out, and with the border blacked out.](images/what-the-network-sees.png)

With the middle blacked out, almost no lung tissue is left: only shoulders, arms, the abdomen below the diaphragm and the edge of the film.

![Dumbbell chart of AUC with whole images and with lungs blacked out, in three settings. 2020 recipe: 0.99 and 0.99. More data and a modern network: 0.99 and 0.97. One hospital: 0.82 and 0.72.](images/lungs-hidden.png)

| The 2020 recipe, trained on | Accuracy on held-out patients | AUC |
|:---|---:|---:|
| Whole X-rays | 96.7% | 0.993 |
| **Lungs blacked out** | **95.9%** | **0.991** |
| Border blacked out | 96.4% | 0.993 |
| No image at all: logistic regression on six numbers about the file | 98.0% | 0.998 |

The last row uses no neural network. It knows the width and height of the file in pixels, their ratio, the average brightness, the contrast, and whether the file was saved in colour. That is enough to beat the network, because the two groups of files were made differently: the children's X-rays are twice as large (2.2 megapixels against 1.1), wider, and all stored in greyscale, while 70% of the adults' are stored as colour files.

The numbers are the mean of three trainings with different random seeds. The patients in the test were never seen in training, and no patient has images on both sides.

## Finding 3: the 2020 notebook measured itself wrongly, twice

Reading the old notebook again, I found two mistakes in how it scored itself. They point in opposite directions, which is why the notebook ends on a contradiction that I did not resolve at the time: a training log that says 98%, and a final report that says the network finds 14% of the COVID-19 cases.

**The 98% was optimistic.** The test set was passed to Keras as the validation set. It decided when training stopped. A number that takes part in training is not a test result.

**The 14% was an accident.** The last cells compare the predictions with the true labels:

```python
predictions = cnn.predict(test_iterator)  # in shuffled order
confusion_matrix(test_iterator.classes, predictions_series)  # labels in file order
```

Keras shuffles the images of a `flow_from_directory` iterator unless told not to. The predictions came back in shuffled order and were compared with the labels in file order, so each prediction was scored against a random patient. The result is exactly what chance gives: the network called 33 of 263 images COVID-19, so about 4 of the 29 real cases were "found". The notebook reports 4. [One of the tests](tests/test_metrics.py) reproduces this effect.

Other points from the review:

| In the 2020 notebook | Consequence |
|:---|:---|
| No random seed; ten random COVID-19 images moved to the test set on every run | No run could be repeated |
| Images assigned to training or test one by one | X-rays of one patient could land on both sides |
| Accuracy as the only measure, with 89% of the test set healthy | Calling everybody healthy scores 89% |
| Windows paths typed into the code, data folder not in the repository, no list of dependencies | Nobody else could run it, including me six years later |
| Five versions of the trained network, 58 MB each, committed to git | A repository of 480 MB for one notebook |
| No description of the project | A visitor could not tell what it was |

## Finding 4: more data does not fix it

My first thought on coming back to the project was the obvious one: there is far more open data now, so use more of it, and use adults as the healthy group. I did that.

- **Images:** 5,567 instead of 1,921, from 5,143 patients and five collections. The children's hospital is not among them.
- **COVID-19:** 719 X-rays from four collections (Cohen, Hannover, Figure 1, Actualmed).
- **Without COVID-19:** 4,848 X-rays, most of them a random sample of 4,500 adult patients of the NIH Clinical Center.
- **Network:** a ResNet-18 pretrained on ImageNet instead of a network trained from scratch.
- **Split:** by patient, into training, validation and test (70/15/15).
- **External test:** all 852 patients of Granada, a hospital that contributed nothing to the training.

![Left: two ROC curves, one hugging the top-left corner for the network's own test set, one much lower for Granada. Right: bars of COVID-19 patients found and people without COVID-19 cleared, on the own test set and in Granada.](images/more-data.png)

| | Its own test set | Granada |
|:---|---:|---:|
| AUC | 0.99 | 0.76 |
| COVID-19 patients found | 91% | 42% |
| People without COVID-19 cleared | 95% | 89% |

On patients held out from its own collections, the network looks excellent. In Granada it misses more than half of the patients.

This network is better than the one of 2020, and part of that is real: it has seen the lungs of adults with and without pneumonia. But the same controls give it away:

- **With the lungs blacked out** it still reaches an AUC of 0.97 on its own test set.
- **Without any image**, the six numbers about the file reach 0.93.
- **Its mistakes follow the collection.** Among the people without COVID-19 in its test set, it raises the alarm for 1% of those from the NIH, and for 19% of the healthy people from a collection that also holds COVID-19 patients (21 people, so a rough figure).

The shortcut has only changed its shape. Children against adults became "an image from the NIH" against "an image from a COVID-19 collection". Blacking out the border, so that the network has to look at the middle of the image, hardly helps in Granada either: the AUC goes from 0.76 to 0.77.

The lesson is not about the amount of data. A collection that holds one class only cannot teach the difference between the classes, however large it is. What is needed is both classes from the same place.

## Finding 5: what an honest model can do

One open collection was built to avoid all of this. For COVIDGR-1.0, radiologists of the Hospital Universitario San Cecilio in Granada collected 426 X-rays of patients with a positive RT-PCR test, taken within a day of the test, and 426 negative ones: the same hospital, the same equipment, the same view ([Tabik et al., 2020](#references)). They also rated how much pneumonia each positive X-ray shows, from "looks normal" to severe.

I trained the pretrained ResNet-18 inside this collection with five-fold cross-validation, on the folds the authors published, five times over (25 trainings).

![Bar chart of the share the network gets right in Granada. With COVID-19: severe 97%, moderate 83%, mild 57%, X-ray looks normal 31%. Without COVID-19: 78%. Circles mark the same shares with the lungs blacked out: 75%, 75%, 63%, 38% and 65%.](images/same-hospital.png)

- **Accuracy: 73.9%** (standard deviation over the trainings: 3.5), AUC 0.82. The authors' best method reaches 76.2% (2.7) on the same folds, so a plain ResNet-18 is within the noise of the published result.
- **COVID-19 found: 70%. People without it cleared: 78%.**
- **By severity:** 97% of the severe cases are found, 83% of the moderate, 57% of the mild, and 31% of the patients whose X-ray a radiologist rated as normal.

That is a long way from 98%, and it fits how the disease behaves. Early on, a chest X-ray often shows nothing, and a network cannot find what is not on the film.

### Even here, the border knows something

I ran the control of Finding 2 on my own honest benchmark. The six numbers about the file are now useless (53%, AUC 0.54): the files of the two groups are alike, as they should be. But a network trained with the lungs blacked out still gets **65%** right (AUC 0.72), where a coin gets 50% and the whole X-ray 74%. With the border blacked out instead, it gets 76%.

So even inside one hospital, the two groups differ in something that shows at the edge of the film. More of the positive patients are men (55% against 44%), and age and build raise the risk of ending up in hospital with COVID-19. I cannot tell from the images which of these the network picks up.

The circles in the chart show where the lungs matter. For severe and moderate cases, seeing the lungs raises the share found from 75% to 97% and 83%. For mild cases, and for X-rays that look normal, the network that sees the lungs does no better than the one that does not. What this network reads from the lungs is pneumonia that a radiologist would see as well. Where there is none yet, it falls back on who the patient is.

## Where the networks look

Grad-CAM marks the regions of an image that pushed a network towards its answer ([Selvaraju et al., 2017](#references)). The maps are coarse and easy to over-read, so they illustrate the findings above and prove nothing by themselves. The proof is the experiment that blacks out the lungs.

![Eight X-rays with orange overlays. Top row: the 2020 network on a healthy child, two healthy adults and an adult with COVID-19; the orange sits mostly at the dark sides of the image. Bottom row: the Granada network on a severe case, a moderate case, a positive patient whose X-ray looks normal, and a patient without COVID-19.](images/where-it-looks.png)

The examples were chosen by a fixed rule (the middle one of each group by file name), not by how their maps look.

## All results

This table is generated from [results/](results) by `covid-cxr report`, and CI fails if the two disagree. Where a network was trained several times, the numbers are the mean over the trainings.

<!-- results:start -->
| Trained on | What the model sees | Tested on | Accuracy | COVID-19 found | Others cleared | AUC |
|:---|:---|:---|---:|---:|---:|---:|
| June 2020: the saved network | Whole X-ray | As in 2020: healthy children, adults with COVID-19 | 98.7% | 99.1% | 97.8% | 0.997 |
| June 2020: the saved network | Whole X-ray | Healthy adults (USA), adults with COVID-19 | 19.8% | 99.1% | 7.5% | 0.68 |
| June 2020: the saved network | Whole X-ray | Granada | 54.1% | 96.0% | 12.2% | 0.65 |
| 2020 data, 2020 network, trained again | Whole X-ray | Held-out patients of the same collections | 96.7% | 96.5% | 96.8% | 0.993 |
| 2020 data, 2020 network, trained again | **Lungs blacked out** | Held-out patients of the same collections | 95.9% | 92.5% | 96.9% | 0.991 |
| 2020 data, 2020 network, trained again | Border blacked out | Held-out patients of the same collections | 96.4% | 96.5% | 96.3% | 0.993 |
| 2020 data, 2020 network, trained again | No image: six numbers about the file | Held-out patients of the same collections | 98.0% | 92.5% | 99.6% | 0.998 |
| 2020 data, 2020 network, trained again | Whole X-ray | Granada | 53.9% | 95.4% | 12.4% | 0.63 |
| Five collections, no children, ResNet-18 | Whole X-ray | Held-out patients of the same collections | 94.9% | 91.2% | 95.4% | 0.99 |
| Five collections, no children, ResNet-18 | **Lungs blacked out** | Held-out patients of the same collections | 90.4% | 91.8% | 90.2% | 0.97 |
| Five collections, no children, ResNet-18 | No image: six numbers about the file | Held-out patients of the same collections | 91.8% | 60.8% | 96.4% | 0.93 |
| Five collections, no children, ResNet-18 | Whole X-ray | Granada | 65.2% | 41.8% | 88.6% | 0.76 |
| Five collections, no children, ResNet-18 | Border blacked out | Granada | 70.8% | 61.8% | 79.8% | 0.77 |
| Granada, ResNet-18, cross-validated | Whole X-ray | Granada, held-out patients | 73.9% | 70.2% | 77.6% | 0.82 |
| Granada, ResNet-18, cross-validated | **Lungs blacked out** | Granada, held-out patients | 65.2% | 65.5% | 64.8% | 0.72 |
| Granada, ResNet-18, cross-validated | Border blacked out | Granada, held-out patients | 75.8% | 71.6% | 80.1% | 0.83 |
| Granada, ResNet-18, cross-validated | No image: six numbers about the file | Granada, held-out patients | 52.9% | 53.0% | 52.8% | 0.54 |
<!-- results:end -->

"COVID-19 found" is the sensitivity and "others cleared" the specificity, both at the threshold of 0.5. AUC is the chance that a random COVID-19 patient gets a higher score than a random person without it: 1.0 is perfect and 0.5 a coin toss. The confidence intervals of every number are in [results/](results).

## What I would tell myself in 2020

1. **Ask where each class comes from before training anything.** If the two classes come from two places, the network will learn the places. No architecture and no amount of data repairs that.
2. **A result that is too good is a finding about the data.** 98% on a problem that radiologists find hard should have started the investigation, not ended it.
3. **Test on data from somewhere else.** A held-out part of the same collection shares all of its quirks. The honest number is the one from a hospital the model has never seen.
4. **Try to break the result.** Hide the part of the image that should matter. Fit the simplest possible model on the file sizes. If the score survives, the network is not doing what it seems to do.
5. **Keep the test set out of training entirely**, including out of early stopping, and split by patient.
6. **Report how many sick people are found and how many healthy people are cleared**, with intervals. Accuracy on an unbalanced test set hides both.
7. **Write down the seed, the dependencies and the source of the data.** In 2026 I could re-examine this project only because the trained network had been saved. The data had not.

## The data

Seven open collections, 12,374 X-rays, none of which needs an account. Every file is pinned by a SHA-256 checksum or, for GitHub source archives, by its commit. Nothing is redistributed here: the pipeline downloads the data from its publishers.

| Collection | Who is on the X-rays | X-rays used | With COVID-19 | Licence |
|:---|:---|---:|---:|:---|
| [Chest X-ray images (pneumonia)](https://data.mendeley.com/datasets/rscbjbr9sj/2), Kermany et al. | Children aged 1 to 5, one hospital in Guangzhou, before the pandemic | 5,824 | 0 | CC BY 4.0 |
| [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC), Wang et al. | Adults, NIH Clinical Center, USA, 1992 to 2015. A random sample, one X-ray per patient | 4,500 | 0 | No restrictions |
| [COVID-19 image data collection](https://github.com/ieee8023/covid-chestxray-dataset), Cohen et al. | Mostly adults with COVID-19 or another pneumonia, from papers and radiology websites | 683 | 467 | Per image, mostly CC BY-NC-SA |
| [COVID-19 image repository](https://github.com/ml-workgroup/covid-19-image-repository), Winther et al. | Adults with COVID-19, Hannover Medical School | 162 | 162 | CC BY 3.0 |
| [Actualmed initiative](https://github.com/agchung/Actualmed-COVID-chestxray-dataset), COVID-Net team | Patients with and without COVID-19, collected with a Spanish provider | 185 | 58 | Research use |
| [Figure 1 initiative](https://github.com/agchung/Figure1-COVID-chestxray-dataset), COVID-Net team | Cases submitted by clinicians | 37 | 32 | Research use |
| [COVIDGR-1.0](https://github.com/ari-dasci/OD-covidgr), Tabik et al. | Adults, one hospital in Granada, same equipment: 426 with a positive RT-PCR test, 426 negative | 852 | 426 | Released for research; cite the paper |

The Guangzhou collection is fetched from its copy on the Hugging Face hub (`hf-vision/chest-xray-pneumonia`), because its original host blocks scripts, and the NIH images from a mirror there (`alkzar90/NIH-Chest-X-ray-dataset`). Both are pinned to a revision.

What the pipeline does with them:

- **One table for everything.** [manifest.py](src/covid_cxr/manifest.py) reads each collection in its own format (Parquet, tar, zip, loose files) into one table: image, collection, patient, label, view, age, sex, licence.
- **A sample without the download.** The NIH collection is 45 GB in twelve zip files. [remote_zip.py](src/covid_cxr/remote_zip.py) reads the table of contents at the end of each zip and requests only the byte ranges of the 4,500 sampled images: 1.7 GB. The sample is a [list in the repository](src/covid_cxr/nih_sample.csv), so everyone gets the same patients.
- **Duplicates.** 131 X-rays are copies of another one, found with a perceptual hash and, for 81 images that the Cohen collection took from Hannover, by file name. Copies are left out, and patients who share an image are treated as one patient, so that nobody ends up on both sides of a split.
- **Two things the duplicate check turned up.** A pre-pandemic X-ray of a child from the Guangzhou collection appears in the Figure 1 collection labelled as COVID-19. One image of COVIDGR has a different name in the archive than in the authors' own lists. Both are handled and documented in the code.
- **Splits by patient**, never by image ([splits.py](src/covid_cxr/splits.py)).

The X-rays shown in the figures of this page come from the Guangzhou, NIH, Cohen (images licensed CC BY), Hannover and Granada collections, and are reproduced with credit to their authors.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/), 10 GB of disk and, ideally, a GPU.

```bash
uv sync --locked
make data          # downloads and verifies 5.5 GB, decodes every image once     (20 min)
make experiments   # the four experiments                                        (45 min on an Apple M5 Pro)
make figures       # redraws every figure in images/
make report        # writes the results table into this README
```

Or one experiment at a time: `uv run covid-cxr run legacy`, `shortcut`, `multisource` or `samehospital`. The first two take a few minutes.

`make ci` runs what CI runs: linting, strict type checking, and 85 tests. The tests need no data. They train small networks on synthetic images, read a miniature copy of all seven collections in their original formats, and load the weights of 2020.

On Linux the lockfile installs the CPU build of PyTorch, to keep CI small. For an NVIDIA GPU, point `torch` and `torchvision` at a CUDA index in [pyproject.toml](pyproject.toml).

### Layout

```
legacy/2020/               the original notebook, its logs and the trained network, untouched
src/covid_cxr/
  sources.py               the seven collections: URL, checksum, licence
  remote_zip.py, nih.py    reading single files out of a remote zip; the NIH sample
  manifest.py, images.py   one table for all images; decoding; duplicate detection
  legacy.py                the 2020 network rebuilt in PyTorch, with its 2020 weights
  models.py, train.py      networks, training, the blacked-out views
  metrics.py, splits.py    scores with intervals; splits by patient
  experiments.py           the four experiments
  gradcam.py, figures.py   Grad-CAM; every figure of this page
  report.py                the results table of this page
results/                   every number, as JSON, and every prediction, as CSV
images/                    the figures
tests/                     85 tests
```

## What changed in the code

| 2020 | 2026 |
|:---|:---|
| One notebook, run top to bottom by hand | A package with a command line; each experiment is one command |
| Keras 2.3, no version recorded | PyTorch 2.16, every dependency locked |
| Data copied by hand into folders | Downloaded from the publishers, verified by checksum |
| Random split of images | Split by patient, with a separate validation set |
| The test set chose the stopping epoch | The validation set chooses; the test set is used once |
| Accuracy | Sensitivity, specificity and AUC, with confidence intervals |
| One training run | Three seeds, or 25 cross-validation runs |
| Tested on its own collection | Tested on a hospital it has never seen |
| No tests | 85 tests, linting, strict typing, CI |
| Two hours of training on a CPU | About 20 seconds for the same network on a laptop GPU |

## Limits

- **Granada is one hospital.** 852 patients from the first wave, on one type of machine. It is the cleanest open comparison I know of, and it is small. The numbers of Finding 5 say what is possible there, not everywhere.
- **RT-PCR is the reference**, and it is not perfect either. The collection also does not say how its negative patients were chosen.
- **Blacking out a fixed square is a blunt tool.** In a few X-rays a little lung remains visible at the edge. The 65% that the border gives in Granada is therefore an upper bound on what it knows without the lungs.
- **The 2020 training set cannot be recovered exactly.** The COVID-19 images added by hand in 2020 are not in the repository. The "world-wide" row of the first table may contain images the network was trained on; every other row cannot.
- **Low resolution.** The networks here see 224 x 224 pixels. Faint early changes may need more.
- **None of this is a medical device**, and nothing here should be used to diagnose anyone.

## References

- Cohen, Morrison, Dao, Roth, Duong, Ghassemi. *COVID-19 image data collection: prospective predictions are the future.* arXiv:2006.11988, 2020.
- DeGrave, Janizek, Lee. *AI for radiographic COVID-19 detection selects shortcuts over signal.* Nature Machine Intelligence 3, 2021.
- Geirhos et al. *Shortcut learning in deep neural networks.* Nature Machine Intelligence 2, 2020.
- Kermany et al. *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell 172, 2018.
- Maguolo, Nanni. *A critical evaluation of methods for COVID-19 automatic detection from X-ray images.* Information Fusion 76, 2021.
- Roberts et al. *Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans.* Nature Machine Intelligence 3, 2021.
- Selvaraju et al. *Grad-CAM: visual explanations from deep networks via gradient-based localization.* ICCV, 2017.
- Tabik et al. *COVIDGR dataset and COVID-SDNet methodology for predicting COVID-19 based on chest X-ray images.* IEEE Journal of Biomedical and Health Informatics 24, 2020.
- Wang et al. *ChestX-ray8: hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases.* CVPR, 2017.
- Winther et al. *COVID-19 image repository.* doi:10.6084/m9.figshare.12275009, 2020.

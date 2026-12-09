---
layout: post
toc:
  sidebar: left
title: "Demystifying Multimodal Learning: The Paper Every VLM Researcher Should Read"
date: 2026-12-30 14:14:00
description: A blogpost series on the nuts and bolts of Multimodal Learning
tags: Multimodal-Learning Vision-Language-Modelling
# thumbnail: assets/img/TODO-unbundling-thumbnail.png
thumbnail: https://cdn-uploads.huggingface.co/production/uploads/661d4e74b8f13412f6d48a50/Swoem2o9lRJO2Bs9G6e5Y.png

# community_article_url: https://huggingface.co/blog/MatteoNulli/de-mystifying-multimodal-learning-unbundling
blogpost_url: https://matteonulli.github.io/blog/2026/demystifying_unbundling/
mathjax: true
math: true
mermaid: true
_styles: >
  .mermaid svg { 
    max-width: 100%; 
    height: auto; 
  }
---


<script>
  window.MathJax = {
    tex: {
      inlineMath: [['$', '$'], ['\\(', '\\)']],
      displayMath: [['$$', '$$'], ['\\[', '\\]']]
    }
  };
</script>


##### <b>Matteo Nulli</b>
<!-- ###### <a href="https://huggingface.co/blog/MatteoNulli/de-mystifying-multimodal-learning-unbundling" title="Community Article"><i class="fa-brands fa-hugging-face" style="font-size: 1.75em;"></i></a>  -->
###### <a href="https://matteonulli.github.io/blog/2026/demystifying_unbundling/" title="Blogpost"><i class="fa-regular fa-newspaper" style="font-size: 1.75em;"></i></a>
<br>
<br>


## Introduction

Across the previous installments of `Demystifying Multimodal Learning` we have taken apart the *cost* of vision: we defined <abbr title="Click here for our previous blogpost.">[what a Visual Token (VT) is](https://huggingface.co/blog/MatteoNulli/de-mystifying-multimodal-learning-enabiling-vision)</abbr>, derived formulas to <abbr title="Click here for our previous blogpost.">[calculate # Visual Tokens ( \\( V \\)) across architectures](https://huggingface.co/blog/MatteoNulli/de-mystifying-multimodal-learning-hidden-ineff)</abbr>, and measured their <abbr title="Click here for our previous blogpost.">[impact on inference latency, context windows and VRAM](https://huggingface.co/blog/MatteoNulli/de-mystifying-multimodal-learning-impact-vt-laten)</abbr>.

This post is different. Instead of building a mental model from first principles, we stop to read **one paper** — because it is, in my opinion, the single most clarifying piece of work on how Vision Language Models (VLMs) should actually be built:

<p align="center"><b><a href="https://arxiv.org/abs/2611.17334">Unbundling Multimodal Vision Encoding</a></b> (<a href="#unbundling-2026">Brown et al., 2026</a>, Meta FAIR &amp; NYU).</p>

If you are customizing, fine-tuning, or designing a VLM — picking an encoder, deciding whether to go encoder-free, choosing where to spend your parameter budget — this is the paper to read. It replaces a decade of folklore with a **controlled experiment**, and in doing so answers a question we have all quietly hand-waved:

<p align="center"><code>Does a VLM really need a pretrained vision encoder — and if it needs vision capacity at all, where should that capacity live?</code></p>

The whole contribution rests on one deceptively simple observation: when we reach for a pretrained vision encoder (<a href="#clip-2021">CLIP</a>, <a href="#siglip-2024">SigLIP</a>, <a href="#dinov2-2024">DINOv2</a>, …), we are not making *one* decision. We are silently **bundling three** of them together. This post walks through the four takeaways that fall out once you unbundle them, and then — because the most important takeaway is about *early layers* — we connect it to a second, beautiful paper on the **interpretability of visual tokens inside the LLM** (<a href="#latentlens-2026">Krojer et al., 2026</a>) that, I'll argue, tells us *why* the early-layer result had to be true.


## The Setup: Three Choices Hiding in One Encoder

Today there are broadly three ways to get pixels into a language model:

1. **Pretrained encoder** (e.g. CLIP / SigLIP), frozen or fine-tuned alongside the LLM — the LLaVA recipe (<a href="#visual-instruction-tuning-2023">Liu et al., 2023</a>). <span style="color:#555;">*Used by LLaVA-1.5, Gemma 4.*</span>
2. **Encoder trained from scratch**, jointly with the multimodal backbone. <span style="color:#555;">*Used by Qwen3.5, Kimi-K3.*</span>
3. **Encoder-free**, feeding pixel patches straight into the decoder. <span style="color:#555;">*Used by Inkling, Gemma 4.*</span>

The problem with comparing published models across these families is that they *also* differ in data, architecture, and compute — so you can never tell which knob actually moved the needle. The key insight of <a href="#unbundling-2026">Brown et al. (2026)</a> is that a conventional pretrained encoder bundles **three independent design choices**:

<a id="figure-1"></a>
<div class="mermaid">
graph TD
    A["Pretrained Vision Encoder<br/>(CLIP / SigLIP / DINOv2)"] --> B["① Visual Prior<br/><i>knowledge from upstream pretraining</i>"]
    A --> C["② Dedicated Vision Capacity<br/><i>parameters used only by visual tokens</i>"]
    A --> D["③ Pre-fusion Placement<br/><i>that capacity runs before vision meets text</i>"]
    style A fill:#3498db,stroke:#2c3e50,color:#fff
    style B fill:#ecf0f1,stroke:#bdc3c7
    style C fill:#ecf0f1,stroke:#bdc3c7
    style D fill:#ecf0f1,stroke:#bdc3c7
</div>
<p style="text-align: center; margin-top: 10px; font-size: 0.9em; color: #555; font-style: italic;">
Figure 1: <b>The three choices bundled inside a vision encoder.</b> Prior work varies all of them at once; this paper isolates each.
</p>

To separate them, the authors build a **controlled framework**: every model is pretrained *from scratch on the same data* and compared at **matched lifetime compute** — a metric that, crucially, counts *all* compute spent, including any encoder pretraining (so SigLIP-style pretraining is not "free" FLOPs). Everything is then evaluated on Visual QA and language benchmarks.

With the three axes separated, each one gets its own clean answer.


## The Takeaways

#### Takeaway 1 — The visual prior is (mostly) optional

The first instinct in VLM building is that the encoder's *upstream knowledge* — everything CLIP learned from billions of image–text pairs — is the secret sauce. It isn't.

> *"An encoder trained from scratch together with the backbone is on par with encoders pretrained on the same data."*

Comparing contrastive and captioning priors (MetaCLIP, WebSSL, Cap, CapPa), a **from-scratch encoder matches a pretrained one** under matched lifetime compute. In fact, dedicating a large share of the budget to encoder pretraining only breaks even at a **small 7.5–15% upstream share**; beyond that, *the same FLOPs are better spent on multimodal training*. And the result **holds even if you treat encoder pretraining as free compute**.

<u>Upside</u>: **you can skip the separate pretraining stage** and still get the encoder's benefit.<br>
<u>Downside</u>: it means the convenient "just grab CLIP" default is a habit, not a necessity.

#### Takeaway 2 — Dedicated vision capacity is what actually matters

If the prior is not the secret, what is? **Parameters reserved for vision.**

> *"Encoder-free models trail the from-scratch encoder on Avg. VQA."*

The subtle part: this is **not** just a parameter-count effect. When the authors give an encoder-free model the *same* extra parameters — making the backbone wider or deeper by exactly the encoder's budget — the VQA gap **does not close** (encoder-free ≈ 39.0% vs. scratch encoder 44.4% Avg. VQA, with widening/deepening stuck at ~38.6–38.7%). The conclusion is sharp: *the same parameters are more useful when reserved for vision* than when poured into shared layers.

<u>Upside</u>: a clear budgeting rule — **allocate vision-only capacity**, don't just enlarge the trunk.<br>
<u>Downside</u>: encoder-free purism pays a real, persistent accuracy tax, especially on OCR (25.2% vs. 38.2%).

#### Takeaway 3 — …but that capacity belongs in the *earliest* layers

Here is the result that makes the paper essential reading. If dedicated vision capacity is what matters, does it have to sit *before* fusion, as a standalone encoder? **No.** You can inject it *inside* the backbone — "**in-fusion**" — and it works just as well, provided you put it **early**.

The mechanism is elegant. Each backbone layer keeps its shared weights and gains a **vision-only counterpart** on the attention projections and the FFN, added to the shared output and **zero-initialized** so training starts from the shared model and text tokens are untouched:

$$ P(z_i) = W_P\, z_i + m_i \cdot \Delta W_P\, z_i, \qquad P \in \{Q, K, V, O\} $$

where \\( m_i \\) is a vision indicator that is 1 for visual tokens and 0 for text.

<a id="figure-2"></a>
<div class="mermaid">
graph LR
    subgraph EARLY["Early backbone layers (1–8) — vision-only Δ active"]
      direction TB
      X0["tokens in"] --> ATT["Attention<br/>W + mᵢ·ΔW"]
      ATT --> FFN1["FFN<br/>W + mᵢ·ΔW"]
      FFN1 --> X1["tokens out"]
    end
    subgraph LATE["Later layers — shared weights only"]
      direction TB
      Y0["tokens in"] --> ATT2["Attention (shared)"]
      ATT2 --> FFN2["FFN (shared)"]
      FFN2 --> Y1["tokens out"]
    end
    X1 --> Y0
    style EARLY fill:#eafaf1,stroke:#2ecc71
    style LATE fill:#f8f9fa,stroke:#bdc3c7
</div>
<p style="text-align: center; margin-top: 10px; font-size: 0.9em; color: #555; font-style: italic;">
Figure 2: <b>In-fusion.</b> Vision-only modules (\( \Delta W \)) are added to a shared residual stream and concentrated in the first layers; later layers stay shared.
</p>

Placement is everything. The authors compare putting the vision-only budget early (layers 1–8), spread out, or late (layers 21–28):

> *"Placing the modules in the first eight layers matches the scratch encoder."*

Early in-fusion scores **45.0% Avg. VQA** (matching the scratch encoder's 44.4%), while **late** placement collapses to **35.1%** — *worse than encoder-free*. The gains are largest exactly where fine visual detail matters: **OCR and chart understanding**. And it holds at scale: an encoder-free model needs roughly **3× the compute** to match in-fusion on VQA and caption loss.

<u>Upside</u>: **no separate encoder needed** — fold vision capacity into the first few layers.<br>
<u>Downside</u>: it is a *placement* result, not a free lunch; late or evenly-spread capacity underperforms.

#### Takeaway 4 — It scales, generalizes, and is faster to serve

The findings are not a small-model artifact. They **hold across backbone sizes, when encoder pretraining is treated as free, and when starting from a pretrained language model** (midtraining). And there is a deployment bonus: because in-fusion has **no standalone encoder to run serially before the backbone starts**, it **lowers time-to-first-token (TTFT)** relative to a pre-fusion encoder at comparable accuracy.

<u>Upside</u>: better **latency** *and* comparable quality — a rare combination.<br>
<u>Downside</u>: encoder-free is still the absolute fastest, but it pays for that speed in VQA accuracy.

The paper's one-line recommendation sums it up: **dedicated vision capacity, trained jointly with the backbone, and placed early within it.**


## Why Early Layers? Reading the Visual Tokens Inside the LLM

Takeaway 3 is the one I kept thinking about. *Why* should vision capacity be most valuable in the **first** layers and nearly useless in the last? Intuitively it made sense to me: if the model is going to use visual information to reason, it needs that information processed and integrated *before* the bulk of reasoning happens. 

A clue comes from a second, independent paper that never set out to answer this architectural question at all — it set out to *interpret* what visual tokens mean once they are inside the LLM: **LatentLens: Revealing Highly Interpretable Visual Tokens in LLMs** (<a href="#latentlens-2026">Krojer et al., 2026</a>, ICML 2026).

#### The tool: LatentLens vs. LogitLens

The classic way to "read" an internal representation is the **LogitLens** (<a href="#logit-lens-2020">nostalgebraist, 2020</a>): project it through the model's unembedding matrix and see which vocabulary token it points to. For visual tokens this works badly — it returns subwords, punctuation, or junk, and it **degrades at early layers**. This is where the field got the impression that visual tokens are "uninterpretable," especially early on.

LatentLens changes the *reference space*. Its core insight:

> *"The most natural comparison for visual token representations are contextual text representations, and not the LLM embedding or unembedding matrix."*

Concretely, it runs a large text corpus (<a href="#visual-genome-2017">Visual Genome</a> sentences) through the LLM, stores the **contextualized** token representations *at every layer*, and then interprets a visual token by nearest-neighbor search against those — returning the *surrounding sentences* as a description. Both lenses are training-free; LatentLens just compares against the right thing.

#### The finding: visual tokens are interpretable at *every* layer

Across **15 VLMs** (9 controlled combinations of OLMo-7B / Qwen2-7B / LLaMA3-8B × CLIP / DINOv2 / SigLIP, plus off-the-shelf <a href="#molmo-2024">Molmo</a>, LLaVA-1.5, <a href="#llava-next-2024">LLaVA-NeXT</a>, Qwen2-VL and <a href="#qwen2-5-vl-2025">Qwen2.5-VL</a>), the picture flips entirely:

<div style="margin-top: 1.5rem; margin-bottom: 1.5rem; font-family: sans-serif; width: 100%;">
    <table style="margin-left: auto; margin-right: auto; border-collapse: collapse; border: 1px solid #dee2e6; box-shadow: 0 2px 5px rgba(0,0,0,0.05); min-width: 55%;">
        <thead>
            <tr style="background-color: #f8f9fa; border-bottom: 2px solid #dee2e6;">
                <th style="padding: 10px 18px; text-align: left; border: 1px solid #dee2e6;">Method</th>
                <th style="padding: 10px 18px; text-align: center; border: 1px solid #dee2e6;">Avg. interpretable VTs</th>
            </tr>
        </thead>
        <tbody>
            <tr style="border-bottom: 1px solid #dee2e6;">
                <td style="padding: 10px 18px; border: 1px solid #dee2e6; font-weight: bold;">LatentLens</td>
                <td style="padding: 10px 18px; border: 1px solid #dee2e6; text-align: center;"><span style="background-color: #2ecc71; color: white; padding: 3px 10px; border-radius: 4px; font-weight: bold;">~68%</span></td>
            </tr>
            <tr style="border-bottom: 1px solid #dee2e6;">
                <td style="padding: 10px 18px; border: 1px solid #dee2e6;">EmbeddingLens</td>
                <td style="padding: 10px 18px; border: 1px solid #dee2e6; text-align: center;">~32%</td>
            </tr>
            <tr style="border-bottom: 1px solid #dee2e6;">
                <td style="padding: 10px 18px; border: 1px solid #dee2e6;">LogitLens</td>
                <td style="padding: 10px 18px; border: 1px solid #dee2e6; text-align: center;">~24%</td>
            </tr>
        </tbody>
    </table>
    <p style="text-align: center; margin-top: 12px; font-size: 0.9em; color: #555; font-style: italic;">
        Table 1: <b>Average visual-token interpretability</b> across 15 VLMs and all layers (<a href="#latentlens-2026">Krojer et al., 2026</a>). With the right reference space, ~2 in 3 visual tokens are interpretable — vs. ~1 in 4 under LogitLens.
    </p>
</div>

With LatentLens, **the majority of visual tokens are interpretable across all studied models and all layers — including layer 0**, in the 60–85% range, where LogitLens had reported under 25% at lower layers. Visual tokens were never uninterpretable; we were just holding the wrong ruler.

#### A subtlety: the "Mid-Layer Leap"

When you ask *which* text representations a visual token is closest to, the answer is not the layer-matched ones. Even at the very **input** (layer 0), a visual token aligns most strongly with **mid-layer** text representations (around layers 8–16). For OLMo-7B + SigLIP, the nearest neighbors of a layer-0 visual token are predominantly from *layer 8*.

In other words, in an **encoder + projector** VLM the visual tokens enter the LLM **already sitting in semantic, mid-level space** — not raw lexical space. The lightweight projector isn't just translating pixels to word-embeddings; it lands them where the model's *contextualized meaning* lives. (This is also why a shallow MLP projector suffices, and it supports the <a href="#platonic-2024">Platonic Representation Hypothesis</a> — that vision and language systems converge to a shared representational geometry.)

#### "But wait — in-fusion has no encoder"

Here we have to be careful, because the two papers describe **different paradigms**, and glossing over that would make the link bogus. LatentLens studies encoder + projector VLMs: by the time a visual token reaches layer 0, a full vision encoder has *already* done the heavy lifting — which is *why* the token is semantic from the start. In-fusion (Unbundling) has **no encoder**: raw image patches are fed straight in, so at the first layers the visual tokens carry *very little* semantic meaning. So the statement "visual tokens are semantic the moment they enter the LLM" is a property of the **encoder** paradigm, and it does **not** transfer to in-fusion.

Does the bridge survive? It does — but the right bridge is *not* "tokens are already semantic." It is this:

<p align="center"><code>The transformation from raw visual signal to language-aligned semantics is a front-of-stack operation.</code></p>

Both papers are telling us *where that transformation lives* — they just sit on opposite sides of it:

- In **encoder + projector**, the transformation is **outsourced** to a dedicated module that runs *before* the LLM. LatentLens measures the *result*: tokens arrive already in mid-level semantic space and stay interpretable throughout.
- In **in-fusion**, there is no such module, so the **early backbone layers must perform that transformation themselves**. That is exactly why dedicated vision capacity has to sit in layers 1–8, and why pushing it to layers 21–28 collapses performance: by mid-stack the tokens must *already have become* semantic, or the rest of the network has nothing to reason over. Late capacity tries to build the bridge after everyone has crossed the river.

Seen this way the two results are complementary, not contradictory: one shows the vision→semantic transformation *already completed* (encoder), the other shows *where it must happen* once you remove the encoder (early). And the deeper claim underneath both **is** paradigm-independent — vision and language representation spaces are structurally close (LatentLens finds even <a href="#dinov2-2024">DINOv2</a>, trained with *no* language supervision, highly interpretable). That structural compatibility is why a *small* amount of early vision capacity is enough to map patches into the shared geometry: in-fusion isn't building a bridge from nothing, the two shores were already near.

#### A prediction worth testing

To be honest about it: LatentLens never looked at an in-fusion model, so the link above is a **hypothesis**, not a measurement. But it is a *falsifiable* one. Run LatentLens across the layers of an in-fusion VLM and you should see visual tokens start **uninterpretable** at layer 0 (they are raw patches) and **become** interpretable across precisely the early layers where the vision-only \\( \Delta W \\) modules live — then plateau. If instead they only turned interpretable deep in the stack, the early-placement story would be in trouble. That experiment is, to me, the obvious next step joining these two papers.


## Conclusions & Key Takeaways

<div style="margin-top: 2rem; margin-bottom: 2rem; font-family: sans-serif; width: 100%;">
    <table style="margin-left: auto; margin-right: auto; border-collapse: collapse; border: 1px solid #dee2e6; box-shadow: 0 2px 5px rgba(0,0,0,0.05); min-width: 60%;">
        <thead>
            <tr style="background-color: #f8f9fa; border-bottom: 2px solid #dee2e6;">
                <th style="padding: 12px 20px; text-align: left; border: 1px solid #dee2e6;">Design Axis</th>
                <th style="padding: 12px 20px; text-align: left; border: 1px solid #dee2e6;">The Verdict</th>
                <th style="padding: 12px 20px; text-align: center; border: 1px solid #dee2e6;">Recommendation</th>
            </tr>
        </thead>
        <tbody>
            <tr style="border-bottom: 1px solid #dee2e6;">
                <td style="padding: 12px 20px; border: 1px solid #dee2e6; font-weight: bold;">Visual prior</td>
                <td style="padding: 12px 20px; border: 1px solid #dee2e6;">From-scratch encoder matches a pretrained one at matched compute</td>
                <td style="padding: 12px 20px; border: 1px solid #dee2e6; text-align: center;">
                    <span style="background-color: #95a5a6; color: white; padding: 4px 10px; border-radius: 4px; font-size: 0.85em; font-weight: bold; white-space: nowrap; display: inline-block;">Optional</span>
                </td>
            </tr>
            <tr style="border-bottom: 1px solid #dee2e6;">
                <td style="padding: 12px 20px; border: 1px solid #dee2e6; font-weight: bold;">Dedicated vision capacity</td>
                <td style="padding: 12px 20px; border: 1px solid #dee2e6;">Encoder-free trails even when the backbone is enlarged by the same budget</td>
                <td style="padding: 12px 20px; border: 1px solid #dee2e6; text-align: center;">
                    <span style="background-color: #e74c3c; color: white; padding: 4px 10px; border-radius: 4px; font-size: 0.85em; font-weight: bold; white-space: nowrap; display: inline-block;">Essential</span>
                </td>
            </tr>
            <tr style="border-bottom: 1px solid #dee2e6;">
                <td style="padding: 12px 20px; border: 1px solid #dee2e6; font-weight: bold;">Placement</td>
                <td style="padding: 12px 20px; border: 1px solid #dee2e6;">In-fusion in layers 1–8 matches a pre-fusion encoder &amp; lowers TTFT; late placement fails</td>
                <td style="padding: 12px 20px; border: 1px solid #dee2e6; text-align: center;">
                    <span style="background-color: #2ecc71; color: white; padding: 4px 10px; border-radius: 4px; font-size: 0.85em; font-weight: bold; white-space: nowrap; display: inline-block;">Early, in-fusion</span>
                </td>
            </tr>
        </tbody>
    </table>
    <p style="text-align: center; margin-top: 15px; font-size: 0.9em; color: #555; font-style: italic;">
        Table 2: <b>Unbundling the vision encoder</b> — the three design axes and their verdicts (<a href="#unbundling-2026">Brown et al., 2026</a>).
    </p>
</div>

Here are the **key takeaways** to carry into your next VLM:

- *Stop paying for priors you don't need:* under matched compute, a jointly-trained-from-scratch encoder matches a pretrained one — the separate pretraining stage is a convenience, not a requirement.
- *Reserve capacity for vision:* it is **vision-only parameters**, not raw parameter count, that drive visual understanding. Widening the shared trunk does not substitute.
- *Go early:* if you add that capacity in-fusion, concentrate it in the **first layers** — that is where the raw-visual→semantic transformation has to happen, and where it buys the most, especially for OCR and charts. It also serves faster.
- *Interpretability backs the intuition:* <a href="#latentlens-2026">LatentLens</a> shows vision and language spaces are structurally close, so early layers can map patches into semantic space cheaply — though confirming this *inside* an in-fusion model is still an open experiment.

If you only read one VLM-design paper this year, make it <a href="#unbundling-2026">Unbundling Multimodal Vision Encoding</a> — and read it next to <a href="#latentlens-2026">LatentLens</a> to see how its early-layer result connects to the way VLMs actually represent vision.


## Citation

If you use this work, please cite:

{% highlight bibtex %}
@misc{nulli2026unbundlingread,
  title={Demystifying Multimodal Learning: The Paper Every VLM Researcher Should Read},
  author={Nulli, Matteo},
  year={2026},
  howpublished={Available at \url{https://matteonulli.github.io/blog/2026/demystifying_unbundling/}},
  note={Blog post}
}
{% endhighlight %}


<br>


**References**
<div id="references-section">

<a id="unbundling-2026" class="bib-item">Brown Ellis, Hoang Chris, Qian Shengyi, Li Shang-Wen, Lewis Mike, Ghazvininejad Marjan, Zettlemoyer Luke, Beyer Lucas, Ren Mengye, Verbeek Jakob, Xie Saining, Xu Hu. (2026). Unbundling Multimodal Vision Encoding. arXiv preprint arXiv:2611.17334. URL https://unbundling.github.io.</a>

<a id="latentlens-2026" class="bib-item">Krojer Benno, Nayak Shravan, Mañas Oscar, Adlakha Vaibhav, Elliott Desmond, Reddy Siva, Mosbach Marius. (2026). LatentLens: Revealing Highly Interpretable Visual Tokens in LLMs. In Proceedings of the International Conference on Machine Learning (ICML). arXiv preprint arXiv:2602.00462.</a>

<a id="visual-instruction-tuning-2023" class="bib-item">Liu Haotian, Li Chunyuan, Wu Qingyang, Lee Yong Jae. (2023). Visual Instruction Tuning. arXiv preprint arXiv:2304.08485.</a>

<a id="llava-next-2024" class="bib-item">Liu Haotian, Li Chunyuan, Li Yuheng, Li Bo, Zhang Yuanhan, Shen Sheng, Lee Yong Jae. (2024). LLaVA-NeXT: Improved Reasoning, OCR, and World Knowledge. Blog post (January 2024). URL https://llava-vl.github.io/blog/2024-01-30-llava-next/.</a>

<a id="qwen2-5-vl-2025" class="bib-item">Bai Shuai, Chen Keqin, Liu Xuejing, Wang Jialin, Ge Wenbin, Song Sibo, Dang Kai, Wang Peng, Wang Shijie, Tang Jun, Zhong Humen, Zhu Yuanzhi, Yang Mingkun, Li Zhaohai, Wan Jianqiang, Wang Pengfei, Ding Wei, Fu Zheren, Xu Yiheng, Ye Jiabo, Zhang Xi, Xie Tianbao, Cheng Zesen, Zhang Hang, Yang Zhibo, Xu Haiyang, Lin Junyang. (2025). Qwen2.5-VL Technical Report. arXiv preprint arXiv:2502.13923.</a>

<a id="clip-2021" class="bib-item">Radford Alec, Kim Jong Wook, Hallacy Chris, Ramesh Aditya, Goh Gabriel, Agarwal Sandhini, Sastry Girish, Askell Amanda, Mishkin Pamela, Clark Jack, Krueger Gretchen, Sutskever Ilya. (2021). Learning Transferable Visual Models from Natural Language Supervision. arXiv preprint arXiv:2103.00020.</a>

<a id="siglip-2024" class="bib-item">Zhai Xiaohua, Mustafa Basil, Kolesnikov Alexander, Beyer Lucas. (2023). Sigmoid Loss for Language Image Pre-Training. arXiv preprint arXiv:2303.15343.</a>

<a id="dinov2-2024" class="bib-item">Oquab Maxime, Darcet Timothée, Moutakanni Théo, Vo Huy, Szafraniec Marc, Khalidov Vasil, Fernandez Pierre, Haziza Daniel, Massa Francisco, El-Nouby Alaaeldin, Assran Mahmoud, Ballas Nicolas, Galuba Wojciech, Misra Ishan, Rabbat Michael, Sharma Vasu, Synnaeve Gabriel, Xu Hu, Jegou Hervé, Mairal Julien, Labatut Patrick, Joulin Armand, Bojanowski Piotr. (2024). DINOv2: Learning Robust Visual Features Without Supervision. arXiv preprint arXiv:2304.07193.</a>

<a id="platonic-2024" class="bib-item">Huh Minyoung, Cheung Brian, Wang Tongzhou, Isola Phillip. (2024). The Platonic Representation Hypothesis. arXiv preprint arXiv:2405.07987.</a>

<a id="logit-lens-2020" class="bib-item">nostalgebraist. (2020). Interpreting GPT: The Logit Lens. LessWrong. URL https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens.</a>

<a id="visual-genome-2017" class="bib-item">Krishna Ranjay, Zhu Yuke, Groth Oliver, Johnson Justin, Hata Kenji, Kravitz Joshua, Chen Stephanie, Kalantidis Yannis, Li Li-Jia, Shamma David A., et al. (2017). Visual Genome: Connecting Language and Vision Using Crowdsourced Dense Image Annotations. International Journal of Computer Vision, 123:32–73.</a>

<a id="molmo-2024" class="bib-item">Deitke Matt, Clark Christopher, Lee Sangho, Tripathi Rohun, Yang Yue, Park Jae Sung, Salehi Mohammadreza, Muennighoff Niklas, Lo Kyle, Soldaini Luca, et al. (2024). Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Multimodal Models. arXiv preprint arXiv:2409.17146.</a>

</div>


<style>
  /* Hide all references by default */
  .bib-item { display: none; }
  /* Show only the ones with the 'cited' class */
  .bib-item.cited { display: block; margin-bottom: 10px; }
</style>

{% raw %}
<script>
document.addEventListener("DOMContentLoaded", function() {
    // 1. Find all internal links in the post (usually starting with #)
    const links = document.querySelectorAll('a[href^="#"]');
    const citedIds = new Set();

    links.forEach(link => {
        // Get the ID being linked to (remove the # character)
        const id = link.getAttribute('href').substring(1);
        if (id) citedIds.add(id);
    });

    // 2. Loop through all reference items
    const refItems = document.querySelectorAll('.bib-item');
    refItems.forEach(item => {
        if (citedIds.has(item.id)) {
            item.classList.add('cited'); // This makes it visible via CSS
        }
    });
});
</script>
{% endraw %}

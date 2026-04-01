"""
prompts/fas_prompts.py
======================
Strong prompt engineering for Face Anti-Spoofing (FAS) 6-class classification.

Design philosophy:
  - Multi-template ensemble: different phrasing captures different visual cues
  - FAS-specific vocabulary: emphasizes liveness, texture, depth, material cues
  - Contrastive phrasing: "real human face" vs "spoofing attack"
  - Task-oriented: describes what a CLIP-style model should attend to
"""

from typing import Dict, List

# ============================================================
#  CLASS DESCRIPTIONS
#  Rich semantic descriptions per class for prompt construction
# ============================================================

CLASS_DESCRIPTIONS: Dict[str, Dict] = {
    "realperson": {
        "short": "real person",
        "attributes": [
            "genuine human face",
            "real skin texture",
            "natural facial depth and contour",
            "authentic micro-expressions",
            "natural lighting variation on three-dimensional face",
            "biological liveness cues",
            "natural eye blinking and subtle movement",
            "genuine skin pores and fine wrinkles",
        ],
        "negative_cues": [
            "not a reproduction",
            "not printed or displayed on a screen",
            "not a mask or mannequin",
        ],
        "scene_context": [
            "live biometric authentication",
            "genuine person facing a camera",
            "real human presenting their face for verification",
        ],
    },
    "fake_printed": {
        "short": "printed photo spoof",
        "attributes": [
            "flat two-dimensional face",
            "printed paper texture",
            "ink or toner artifacts",
            "uniform depth without natural facial contour",
            "moiré pattern or halftone dots",
            "glossy or matte paper surface",
            "lack of natural three-dimensional depth",
            "color banding or printing artifacts",
            "edge of printed photograph visible",
        ],
        "negative_cues": [
            "not a real person",
            "no natural skin texture or pores",
        ],
        "scene_context": [
            "spoofing attack using a printed photograph",
            "flat printed paper held in front of camera",
            "photo printout used to deceive face recognition",
        ],
    },
    "fake_mask": {
        "short": "face mask spoof",
        "attributes": [
            "rigid or silicone mask material",
            "artificial skin surface texture",
            "mask boundary or edge artifacts",
            "unnatural uniform skin tone",
            "lack of pore detail or natural skin imperfections",
            "three-dimensional but artificial facial structure",
            "silicone rubber or paper mask",
            "unnatural eye or mouth openings",
            "mismatched lighting between mask and background",
        ],
        "negative_cues": [
            "not a real human face",
            "artificial material not genuine skin",
        ],
        "scene_context": [
            "face mask spoofing attack",
            "three-dimensional mask worn over real face",
            "silicone or paper mask used for identity fraud",
        ],
    },
    "fake_screen": {
        "short": "screen replay spoof",
        "attributes": [
            "digital screen glow or light emission",
            "LCD or OLED display artifacts",
            "screen bezel or device frame visible",
            "pixel grid pattern at close range",
            "screen reflection or glare",
            "backlit emissive display surface",
            "uniform screen brightness without natural shadow",
            "moire interference pattern",
            "video playback on digital display",
        ],
        "negative_cues": [
            "not a real face",
            "displayed on electronic device not genuine person",
        ],
        "scene_context": [
            "screen replay attack on face recognition",
            "face video played on phone or tablet screen",
            "digital device displaying a recorded face",
        ],
    },
    "fake_mannequin": {
        "short": "mannequin or dummy head spoof",
        "attributes": [
            "rigid plastic or resin head",
            "mannequin-like artificial facial features",
            "absence of natural skin texture",
            "painted surface without biological detail",
            "hard material surface reflection",
            "symmetrical perfect facial structure",
            "lack of micro-expressions or natural movement",
            "dummy head or bust figure",
            "wax figure or store mannequin face",
        ],
        "negative_cues": [
            "not alive or biological",
            "made of artificial rigid material",
        ],
        "scene_context": [
            "mannequin head spoofing attack",
            "dummy or doll face presented to camera",
            "rigid artificial head used for identity fraud",
        ],
    },
    "fake_unknown": {
        "short": "unknown spoofing attack",
        "attributes": [
            "ambiguous spoofing artifact",
            "unusual or unclassified spoof medium",
            "non-biological face presentation",
            "digitally altered or synthesized face",
            "deepfake or generated face",
            "unusual texture inconsistency",
            "indeterminate fake face material",
            "anomalous facial presentation not matching real person",
        ],
        "negative_cues": [
            "not a genuine biological face",
            "suspected spoofing medium of unknown type",
        ],
        "scene_context": [
            "unclassified or novel spoofing attack",
            "unusual face presentation of unknown type",
            "anomalous face that appears to be artificially created",
        ],
    },
}


# ============================================================
#  TEMPLATE BANKS
#  Multiple templates per class for ensemble prompting
# ============================================================

# Generic templates (placeholder: {class_desc})
GENERIC_TEMPLATES: List[str] = [
    "a photo of a {class_desc}",
    "a facial image of a {class_desc}",
    "a face recognition image showing a {class_desc}",
    "a biometric sample of a {class_desc}",
    "this is a {class_desc}",
    "an image captured by a camera of a {class_desc}",
    "a close-up face image of a {class_desc}",
]

# FAS-specific task-oriented templates
FAS_SPECIFIC_TEMPLATES: List[str] = [
    "a face anti-spoofing sample labeled as {class_desc}",
    "a liveness detection image showing {class_desc}",
    "a face verification attempt using {class_desc}",
    "in a face anti-spoofing system, this image contains {class_desc}",
    "this face image is a {class_desc} in a presentation attack detection context",
    "a presentation attack detection sample: {class_desc}",
    "identity verification camera image of {class_desc}",
]

# Attribute-rich templates using class-specific vocabulary
ATTRIBUTE_TEMPLATES: List[str] = [
    "a face image with {attr1} and {attr2}, indicating {class_desc}",
    "a facial presentation showing {attr1}, classified as {class_desc}",
    "this face exhibits {attr1}, suggesting it is {class_desc}",
    "face image characterized by {attr1}, typical of {class_desc}",
]

# Contrastive liveness templates
LIVENESS_TEMPLATES: List[str] = [
    "face liveness: {liveness_label}, showing {class_desc}",
    "biometric liveness check result: {liveness_label} ({class_desc})",
    "live or spoof detection: {class_desc}",
]

LIVENESS_LABELS = {
    "realperson": "live",
    "fake_printed": "spoof",
    "fake_mask": "spoof",
    "fake_screen": "spoof",
    "fake_mannequin": "spoof",
    "fake_unknown": "spoof",
}


# ============================================================
#  PROMPT BUILDER
# ============================================================

class FASPromptBuilder:
    """
    Builds rich multi-template prompt sets for FAS classification.

    Usage:
        builder = FASPromptBuilder(classes=["realperson", "fake_printed", ...])
        prompts = builder.build_all_prompts()
        # prompts: {class_name: [list of prompt strings]}
    """

    def __init__(
        self,
        classes: List[str],
        use_generic: bool = True,
        use_fas_specific: bool = True,
        use_attribute: bool = True,
        use_liveness: bool = True,
        max_attrs_per_template: int = 2,
    ):
        self.classes = classes
        self.use_generic = use_generic
        self.use_fas_specific = use_fas_specific
        self.use_attribute = use_attribute
        self.use_liveness = use_liveness
        self.max_attrs_per_template = max_attrs_per_template
        self._validate_classes()

    def _validate_classes(self):
        for c in self.classes:
            if c not in CLASS_DESCRIPTIONS:
                raise ValueError(
                    f"Class '{c}' not found in CLASS_DESCRIPTIONS. "
                    f"Available: {list(CLASS_DESCRIPTIONS.keys())}"
                )

    def _build_class_prompts(self, class_name: str) -> List[str]:
        desc = CLASS_DESCRIPTIONS[class_name]
        short = desc["short"]
        attrs = desc["attributes"]
        scene = desc["scene_context"]
        liveness = LIVENESS_LABELS.get(class_name, "unknown")

        prompts = []

        # Generic templates
        if self.use_generic:
            for tmpl in GENERIC_TEMPLATES:
                prompts.append(tmpl.format(class_desc=short))

        # FAS-specific templates
        if self.use_fas_specific:
            for tmpl in FAS_SPECIFIC_TEMPLATES:
                prompts.append(tmpl.format(class_desc=short))
            # Add scene context sentences
            for scene_desc in scene:
                prompts.append(scene_desc)

        # Attribute-rich templates
        if self.use_attribute and len(attrs) >= 2:
            for i in range(0, min(len(attrs) - 1, 4)):
                attr1 = attrs[i]
                attr2 = attrs[i + 1]
                for tmpl in ATTRIBUTE_TEMPLATES:
                    try:
                        prompts.append(
                            tmpl.format(
                                attr1=attr1,
                                attr2=attr2,
                                class_desc=short,
                            )
                        )
                    except KeyError:
                        pass

        # Liveness templates
        if self.use_liveness:
            for tmpl in LIVENESS_TEMPLATES:
                prompts.append(
                    tmpl.format(liveness_label=liveness, class_desc=short)
                )

        # Deduplicate while preserving order
        seen = set()
        unique = []
        for p in prompts:
            if p not in seen:
                seen.add(p)
                unique.append(p)

        return unique

    def build_all_prompts(self) -> Dict[str, List[str]]:
        """Returns dict: {class_name: [prompt_str, ...]}"""
        return {c: self._build_class_prompts(c) for c in self.classes}

    def get_single_prompt_per_class(self, template_idx: int = 0) -> List[str]:
        """Returns one prompt per class (for quick zero-shot eval)."""
        all_prompts = self.build_all_prompts()
        return [all_prompts[c][template_idx % len(all_prompts[c])] for c in self.classes]

    def summary(self):
        all_prompts = self.build_all_prompts()
        print("=" * 60)
        print("FAS Prompt Builder Summary")
        print("=" * 60)
        for cls, prompts in all_prompts.items():
            print(f"\n[{cls}] ({len(prompts)} prompts)")
            for i, p in enumerate(prompts[:3]):
                print(f"  {i+1}. {p}")
            if len(prompts) > 3:
                print(f"  ... and {len(prompts) - 3} more")


# ============================================================
#  CONTEXT INITIALIZATION STRINGS
#  For CoOp-style prompt learning context token init
# ============================================================

CONTEXT_INIT_STRINGS = {
    "generic": "a photo of a",
    "fas_task": "a face anti-spoofing sample of a",
    "liveness": "face liveness detection showing a",
    "biometric": "biometric verification image of a",
    "empty": "",
}

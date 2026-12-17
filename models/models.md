Model 1:  
CNN backbone with only the last stage unfrozen -> MLP regression  
ConvNeXt-Tiny (stages 1–3 frozen, stage 4 fine-tuned) → MLP (768 → 256 → 128 → 2), ReLU, Dropout (0.4) → GPS regression (X, Y).

Model 2:  
segmentation + CNN -> MLP regression  
ConvNeXt-Tiny (last stage fine-tuned) + frozen SegFormer-B2 → Semantic CNN → Feature concatenation (768 + 128) → MLP (896 → 256 → 128 → 2).

Model 3:
CNN backbone -> MLP regression  
ConvNeXt-Tiny (entire backbone frozen) → MLP (768 → 256 → 128 → 2), ReLU, Dropout (0.4) → GPS regression (X, Y).
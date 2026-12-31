our first comparison can be:

Across 3 modalities (crystal, time_series, dna) and 3 LLM scales (**small**, medium, large): 

* [X] projector, frozen backbone, 2-task
* [X] projector, frozen backbone, LoRA
* [ ] projector, unfrozen backbone, 2-task and 3-task (understanding, generation, text) 

Across 3 modalities and 6 tasks + text, varying 3 LLM scales (**small**, medium, large): 
* [X] projector, frozen backbone, LoRA
* [ ] projector, unfrozen backbone

+ adaptive multi-task loss
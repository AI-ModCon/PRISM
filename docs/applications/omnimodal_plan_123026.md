our first comparison can be:

Across 3 modalities (crystal, time_series, dna) and 3 LLM scales (**small**, medium, large): 

* [X] projector+connector, frozen backbone, 1-task
* [X] projector+connector, frozen backbone, 1-task LoRA
* [X] projector+connector, frozen backbone, 2-task
* [X] projector+connector, frozen backbone, 2-task LoRA
* [ ] projector+connector, unfrozen backbone, 2-task (no text) and 3-task (+text) 

Across 3 modalities and 6 tasks + text, varying 3 LLM scales (**small**, medium, large): 
* [X] projector+connector, frozen backbone, LoRA
* [ ] projector+connector, unfrozen backbone

+ adaptive multi-task loss
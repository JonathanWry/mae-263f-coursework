# Final report

`FinalReport.pdf` and `Presentation.pdf` are the submission files.

## Reports and code

- [Proposal](../proposal/mechae_263F_proposal.pdf)
- [Midterm report](../midterm_report/mechae_263f_midterm_report.pdf)
- [Final report](FinalReport.pdf)
- [Presentation slides](FinalPresentation.pdf)
- [Final project README and run options](../final_project/README.md)
- [Repository README](../README.md)

## Run the simulation

From the repository root, install the dependencies and run the distributed
bow--string--arrow model:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 final_project/distributed_bow_archery.py
```

The last command prints the launch results and opens result plots. To watch the
launch animation, run:

```bash
python3 final_project/distributed_bow_archery.py --animate
```

Run the default model checks with
`python3 final_project/validate_distributed_bow.py`.


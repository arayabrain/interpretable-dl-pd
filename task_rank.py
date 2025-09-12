import glob, os
import csv
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

base_dir = "outputs_tasks" #path to outputs of task separated training
results = []

#for each run file (task)
for path in glob.glob(os.path.join(base_dir, "*", "**", "events.out.tfevents.*"), recursive=True):
    #name of train run
    run_name = os.path.basename(os.path.normpath(path.split(os.sep)[1]))
    run_name = path.split(os.sep)[1] 
    
    #load ev file
    ea = event_accumulator.EventAccumulator(path)
    try:
        ea.Reload()
    except Exception as e:
        print(f"Skipping {path}: {e}")
        continue
    
    # only test accuracy tags
    test_tags = [t for t in ea.Tags()["scalars"] if "test" in t.lower() and "acc" in t.lower()]
    if not test_tags:
        print(f"No test accuracy tag found in {run_name}")
        continue
    
    tag = test_tags[0]
    values = ea.Scalars(tag)
    best_acc = max([x.value for x in values])
    results.append((run_name, tag, best_acc))

#rank
results.sort(key=lambda x: x[2], reverse=True)

for rank, (name, tag, acc) in enumerate(results, 1):
    print(f"{rank:3d}. {name} [{tag}] -> {acc:.4f}")

# Save csv
csv_filename = "tasks_ranked.csv"
with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Rank', 'Run Name', 'Tag', 'Best Test Accuracy'])
    for rank, (name, tag, acc) in enumerate(results, 1):
        writer.writerow([rank, name, tag, acc])
print(f"\nsaved to {csv_filename}")

# Plot results
if results:
    plt.figure(figsize=(12, 6))
    names = [name for name, _, _ in results]
    accs = [acc for _, _, acc in results]
    
    plt.bar(range(len(names)), accs)
    plt.xlabel('Tasks (ranked by acc)')
    plt.ylabel('Best Test Accuracy')
    plt.title('TensorBoard Results: Best Test Accuracy by Run')
    plt.xticks(range(len(names)), names, rotation=45, ha='right')
    plt.tight_layout()
    
    plot_filename = "tasks_ranked.png"
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"saved to {plot_filename}")
else:
    print("no results to plot")
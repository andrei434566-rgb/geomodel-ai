"""Train the local adapter and generate 3D models from descriptions."""

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

from geomodel import export_model
from models import MODELS, Part
from preview import write_preview
from text_cad import PROMPTS, build_response, messages, read_preset


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'training'
MODEL = WORK / 'base-model'
DATA = WORK / 'data'
RUN = WORK / 'pilot'
SEED = 1128

BUILD_ERRORS = (SyntaxError, ValueError, TypeError, RuntimeError)


class CompletionTrainer(Trainer):
    """Compute language-model loss only where assistant tokens are supervised."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs['labels'][:, 1:]
        mask = labels.ne(-100)
        backbone = model.get_base_model().base_model
        hidden = backbone(
            input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
            use_cache=False,
        ).last_hidden_state[:, :-1]
        logits = model.get_output_embeddings()(hidden[mask])
        loss = torch.nn.functional.cross_entropy(logits.float(), labels[mask])
        return (loss, {'loss': loss}) if return_outputs else loss


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def load_model(path: Path, force_cpu: bool = False):
    device = torch.device('cuda' if torch.cuda.is_available() and not force_cpu else 'cpu')
    precision = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, torch_dtype=precision,
        attn_implementation='sdpa',
    ).to(device)
    return model, tokenizer, device, precision


def encode(rows: list[dict], tokenizer, limit: int = 768) -> list[dict]:
    samples = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            messages(row['mode'], row['input']), tokenize=True, add_generation_prompt=True,
        )
        completion = tokenizer(row['output'] + tokenizer.eos_token, add_special_tokens=False).input_ids
        if len(prompt) + len(completion) <= limit:
            samples.append({
                'input_ids': prompt + completion,
                'labels': [-100] * len(prompt) + completion,
            })
    return samples


def train(args) -> None:
    if not torch.cuda.is_available() and not args.cpu:
        raise RuntimeError('CUDA недоступна. Добавьте --cpu для обучения на процессоре.')
    model, tokenizer, device, precision = load_model(args.base, force_cpu=args.cpu)
    model.config.use_cache = False
    adapter = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        layers_to_transform=list(range(model.config.num_hidden_layers - 12, model.config.num_hidden_layers)) if args.cpu else None,
    ))
    adapter.print_trainable_parameters()
    train_rows = read_rows(args.data / 'train.jsonl')
    dev_rows = read_rows(args.data / 'validation.jsonl')
    training = encode(train_rows, tokenizer)
    validation = encode(dev_rows, tokenizer)
    if len(training) != len(train_rows) or len(validation) != len(dev_rows):
        raise ValueError('Часть записей превышает 768 токенов. Требуется подготовить более короткие примеры.')
    print(f'{device} | {precision} | train={len(training)} validation={len(validation)}', flush=True)

    checkpoints = args.run / 'checkpoints'
    trainer = CompletionTrainer(
        model=adapter,
        args=TrainingArguments(
            output_dir=str(checkpoints),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=2,
            learning_rate=3e-4,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            bf16=precision == torch.bfloat16,
            use_cpu=args.cpu,
            logging_steps=5,
            eval_strategy='steps',
            eval_steps=40,
            save_steps=40,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model='eval_loss',
            prediction_loss_only=True,
            label_names=['labels'],
            gradient_checkpointing=args.checkpoint_gradients,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            remove_unused_columns=False,
            report_to='none',
            disable_tqdm=True,
            seed=SEED,
        ),
        train_dataset=training,
        eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8),
    )
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(args.run / 'adapter'))
    trainer.save_metrics('train', trainer.state.log_history[-1])
    (args.run / 'training-log.json').write_text(
        json.dumps(trainer.state.log_history, indent=2) + '\n', encoding='utf-8',
    )
    print(f"Adapter: {args.run / 'adapter'}", flush=True)


def predictions(model, tokenizer, device, mode: str, prompts: list[str]) -> list[str]:
    tokenizer.padding_side = 'left'
    text = [
        tokenizer.apply_chat_template(messages(mode, prompt), tokenize=False, add_generation_prompt=True)
        for prompt in prompts
    ]
    inputs = tokenizer(text, add_special_tokens=False, padding=True, return_tensors='pt').to(device)
    if inputs.input_ids.shape[1] > 1024:
        raise ValueError('Описание превышает допустимую длину.')
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=125 if mode == 'preset' else 370,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def similar_shape(actual: list[Part], expected: list[Part]) -> bool:
    if len(actual) != len(expected):
        return False
    first = [part.shape.BoundingBox() for part in actual]
    second = [part.shape.BoundingBox() for part in expected]
    total_volume = lambda parts: sum(part.shape.Volume() for part in parts)
    measures = [(total_volume(actual), total_volume(expected))]
    for axis in 'xyz':
        measures.append((
            max(getattr(box, axis + 'max') for box in first) - min(getattr(box, axis + 'min') for box in first),
            max(getattr(box, axis + 'max') for box in second) - min(getattr(box, axis + 'min') for box in second),
        ))
    return all(isclose(a, b, rel_tol=0.05, abs_tol=1e-5) for a, b in measures)


def score(mode: str, response: str, expected: str) -> dict:
    try:
        name, shapes = build_response(mode, response)
        if mode == 'preset':
            expected_name, expected_parameters = read_preset(expected)
            _, parameters = read_preset(response)
            return {
                'valid_geometry': True,
                'correct_model': name == expected_name,
                'correct_parameters': name == expected_name and parameters == expected_parameters,
            }
        return {
            'valid_geometry': True,
            'similar_bbox_and_volume': similar_shape(shapes, build_response(mode, expected)[1]),
        }
    except BUILD_ERRORS as error:
        return {'valid_geometry': False, 'error': str(error)}


def make_files(name: str, parts: list[Part], directory: Path, *, embedded: bool = False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.geomodel-', dir=directory) as workspace:
        stage = Path(workspace)
        export_model(name, parts, stage)
        label = MODELS[name].label if name in MODELS else 'Модель по описанию'
        write_preview([(label, parts)], stage / 'preview.html', embedded=embedded)
        for item in sorted(stage.iterdir()):
            item.replace(directory / item.name)


def evaluate(args) -> None:
    base, tokenizer, device, _ = load_model(args.base)
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    rows = read_rows(args.data / 'test.jsonl')
    results = []
    summary = {}
    for mode in PROMPTS:
        subset = [row for row in rows if row['mode'] == mode]
        if not subset:
            raise ValueError(f'В тесте нет примеров для режима {mode}.')
        scores = {'base': Counter(total=len(subset)), 'adapter': Counter(total=len(subset))}
        exported = False
        for offset in range(0, len(subset), 4):
            batch = subset[offset:offset + 4]
            prompts = [row['input'] for row in batch]
            with model.disable_adapter():
                before = predictions(model, tokenizer, device, mode, prompts)
            after = predictions(model, tokenizer, device, mode, prompts)
            for row, original, tuned in zip(batch, before, after):
                entry = {'example': row, 'base': original, 'adapter': tuned}
                for stage, response in (('base', original), ('adapter', tuned)):
                    result = score(mode, response, row['output'])
                    entry[stage + '_score'] = result
                    scores[stage].update(key for key, ok in result.items() if ok is True)
                match = 'correct_parameters' if mode == 'preset' else 'similar_bbox_and_volume'
                if not exported and entry['adapter_score'].get(match):
                    name, shapes = build_response(mode, tuned)
                    make_files(name, shapes, args.run / 'examples' / mode)
                    exported = True
                results.append(entry)
            print(f'{mode}: {min(offset + 4, len(subset))}/{len(subset)}', flush=True)
        summary[mode] = scores
    report = {'summary': summary, 'results': results}
    (args.run / 'evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def generate(args) -> None:
    base, tokenizer, device, _ = load_model(args.base)
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    response, = predictions(model, tokenizer, device, args.mode, [args.description])
    print(response, flush=True)
    name, shapes = build_response(args.mode, response)
    make_files(name, shapes, args.output.resolve())
    print(f"3D-просмотр — {args.output.resolve() / 'preview.html'}")


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='GeoModel AI — 3D-моделирование по тексту.')
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('train', help='Дообучить адаптер на подготовленных примерах.')
    bench = commands.add_parser('evaluate', help='Сравнить модель до и после обучения.')
    text = commands.add_parser('generate', help='Построить 3D-модель по описанию.')
    for command in (fit, bench, text):
        command.add_argument('--base', type=Path, default=MODEL)
    for command in (fit, bench):
        command.add_argument('--data', type=Path, default=DATA)
        command.add_argument('--run', type=Path, default=RUN)
    for command in (bench, text):
        command.add_argument('--adapter', type=Path, default=RUN / 'adapter')
    fit.add_argument('--epochs', type=float, default=2.0)
    fit.add_argument('--cpu', action='store_true')
    fit.add_argument('--batch-size', type=int, default=2)
    fit.add_argument('--max-steps', type=int, default=-1)
    fit.add_argument('--resume', type=Path)
    fit.add_argument('--checkpoint-gradients', action='store_true')
    text.add_argument('--mode', choices=PROMPTS, default='preset')
    text.add_argument('--output', type=Path, default=ROOT / 'output' / 'text')
    text.add_argument('description')
    fit.set_defaults(run_command=train)
    bench.set_defaults(run_command=evaluate)
    text.set_defaults(run_command=generate)
    return parser


def main() -> None:
    parser = arguments()
    options = parser.parse_args()
    try:
        options.run_command(options)
    except (*BUILD_ERRORS, OSError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

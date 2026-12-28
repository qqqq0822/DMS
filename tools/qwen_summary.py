"""Isolated offline inference. Only summarized detection events arrive on stdin."""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    path = sys.argv[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=dtype, device_map={"": device},
        use_safetensors=True
    ).eval()
    for line in sys.stdin:
        generate(json.loads(line), tokenizer, model, device)


SYSTEM_PROMPT = (
    "你是驾驶安全教练，任务是根据监测简报评价驾驶员本人的驾驶行为，并给出安全驾驶建议。"
    "输入数字和等级已核对准确，直接引用，不要自行推算。要求：\n"
    "1. 若‘风险概况’是列表（有告警）：严格输出三行，分别以‘总体情况：’‘重点时段：’‘驾驶建议：’开头。\n"
    "- ‘总体情况’：给出‘监测总时长’时自然带上（未给出则完全不提时长），直接评价驾驶员整体表现（如专注度、疲劳迹象、危险操作频次），概括主要和次要风险及严重程度；"
    "不要逐条罗列‘L1几个、L2几个’的台账式统计，也不用每句加‘疑似’。\n"
    "- ‘重点时段’：从输入‘重点时段’列表中选用最多3条（时间数字必须原样引用，不得自造时间），点评这些时刻驾驶员行为对行车安全的具体危害（如视线离开路面、反应变慢、操作方向盘分心等）。\n"
    "- ‘驾驶建议’：面向驾驶员本人给出具体可执行的安全驾驶建议，可参考输入‘驾驶建议参考’，结合风险严重程度排序，只针对输入中出现过的风险类别。\n"
    "2. 若‘风险概况’是文字‘全程未触发主告警’：严格输出‘总体情况：’‘驾驶建议：’两行；总体情况肯定其本次整体驾驶表现平稳、未检出明显风险行为（可说明不代表绝对安全）；"
    "驾驶建议给保持专注、控制车速、保持车距、适时休息等通用好习惯；绝不提及任何未发生的具体风险动作。\n"
    "3. 面向普通驾驶员表述，少用PERCLOS等专业缩写；若引用数值须客观，偏低/轻微就不要夸大成‘较高’。禁止技术复盘口吻：不要说‘系统提示’‘算法’‘回放’‘核对’‘误报’‘画面光线’，也不要写‘建议检查是否…’。不要推测疾病，不用Markdown加粗，总字数控制在180至280字。"
)

EX_WITH_DUR = (
    {
        "监测总时长": "约300秒（约5.0分钟）",
        "风险概况": [
            "注意力分散：共2个时段（其中L2警告2个），最高等级为L2警告",
            "疑似喝水：共1个时段（其中L1提示1个），最高等级为L1提示",
        ],
        "重点时段": [
            "约40秒至55秒（注意力分散，L2警告，跨度约15秒）",
            "约180秒至190秒（疑似喝水，L1提示，跨度约10秒）",
        ],
        "驾驶建议参考": [
            "驾驶时保持视线关注前方路况，提前设置好导航与车内设备，避免行车途中频繁转头",
            "饮水请在停车时进行，行车途中不要单手长时间离开方向盘，如需饮水请先安全停靠",
        ],
    },
    "总体情况：本次监测约300秒（5分钟）内，驾驶员整体专注度欠佳，两次出现较长时间的注意力分散并达到L2警告级别，另有一次短时喝水动作，属于行车中的明显干扰因素。\n"
    "重点时段：约40秒至55秒的注意力分散持续约15秒，视线长时间偏离前方路况，遇到紧急车况时反应会明显变慢；约180秒至190秒的喝水动作虽短，也会让单手驾驶时间增加。\n"
    "驾驶建议：开车前先把导航、音乐和车内温度调好，行驶中保持视线在前方、双手稳握方向盘；需要喝水时先到安全地带停靠，不要边开车边喝。"
)

EX_NO_DUR = (
    {
        "风险概况": ["注意力分散：共2个时段（其中L2警告2个），最高等级为L2警告"],
        "重点时段": ["约40秒至55秒（注意力分散，L2警告，跨度约15秒）"],
        "驾驶建议参考": [
            "驾驶时保持视线关注前方路况，提前设置好导航与车内设备，避免行车途中频繁转头",
        ],
    },
    "总体情况：本次驾驶中驾驶员多次出现注意力分散，达到L2警告级别，说明行车专注度不足，存在因视线偏离引发追尾或车道偏离的安全隐患。\n"
    "重点时段：约40秒至55秒注意力分散持续约15秒，是本次最需要警惕的一段，长时间未关注前方道路，一旦前车急刹难以及时反应。\n"
    "驾驶建议：出发前提前设好导航并调好车内设备，行车中减少不必要的转头动作；若感觉难以集中注意力，及时驶入安全区域停车调整后再出发。"
)

EX_EMPTY = (
    {"风险概况": "全程未触发主告警", "重点时段": [], "驾驶建议参考": ["继续保持良好驾驶习惯"]},
    "总体情况：本次驾驶过程中驾驶员表现平稳，未出现明显危险驾驶行为或异常状态，整体状态良好，但仍需保持警惕，平稳不代表可以放松戒备。\n"
    "驾驶建议：继续保持专注驾驶、控制车速并与前车保持安全距离，遇到拥堵或长途行驶时放平心态，感觉困倦或不适时尽早到安全地点停车休息。"
)


def generate(data, tokenizer, model, device):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    examples = [EX_WITH_DUR, EX_EMPTY] if data.get("监测总时长") else [EX_NO_DUR, EX_EMPTY]
    for ex_in, ex_out in examples:
        messages.append({"role": "user", "content": json.dumps(ex_in, ensure_ascii=False)})
        messages.append({"role": "assistant", "content": ex_out})
    messages.append({"role": "user", "content": json.dumps(data, ensure_ascii=False)})
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(device)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=420, do_sample=False,
                             repetition_penalty=1.05,
                             pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(json.dumps({"summary": text.strip(), "device": device}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

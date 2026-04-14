##  提示词构建

变分后验：
系统提示：你是xxx，这部分写法借鉴原始变分后验写法，需要强调根据hint构建合理的推理过程
格式要求
基础知识：全部倍率的知识
hint：当前真实倍率；当前真实类别
策略模型
系统提示：你是xxx，这部分写法借鉴原始策略模型写法
格式要求
基础知识：全部倍率的知识
没有hint

## 输出格式：

begin_of_thought -> <think> <think/> （qwen默认）；同时思考格式不需要在提示词中写出因为模型默认就输出这个字段
begin_of_solution -> 改为openai格式的\boxed{}，并且需要提示从xx，yy，zz这几类中原样复制字符串和仅包含答案单词
im_start -> 不需要，采用系统提示词模板并根据这个模板切分im
apply_bespoke_xx_template

这个自定义的构建函数需要修改，使用qwen自带的chat template


系统提示词应该根据一个更偏向医学的方式重构
加入一些grounding提示，例如：可以使用检测框标注某个感兴趣的位置，以辅助思考过程

"<|im_start|>system\nYour role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution. In the Thought section, detail your reasoning process using the specified format: <|begin_of_thought|> {thought with steps separated with '\\n\\n'} <|end_of_thought|> Each Thinking step should include detailed considerations such as analisying questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: <|begin_of_solution|> {final formatted, precise, and clear solution} <|end_of_solution|> Now, try to solve the following question through the above guidelines:<|im_end|>\n<|im_start|>user\n{{question}}<|im_end|>\n<|im_start|>assistant\n<|begin_of_thought|>\n\n"

```
Please structure your response into two main sections: Thought and Solution. In the Thought section, detail your reasoning process using the specified format: <|begin_of_thought|> {thought with steps separated with '\\n\\n'} <|end_of_thought|>
和 The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: <|begin_of_solution|> {final formatted, precise, and clear solution} <|end_of_solution|> Now, try to solve the following question through the above guidelines:<|im_end|>\n<|im_start|>user\n{{question}}<|im_end|>\n<|im_start|>assistant\n<|begin_of_thought|>\n\n这样的格式提示应应当移除，其余内容需要站在医学专业角度重构
```


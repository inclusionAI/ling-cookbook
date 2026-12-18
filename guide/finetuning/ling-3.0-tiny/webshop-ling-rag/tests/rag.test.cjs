const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
require("../web/catalog");
const rag = require("../web/rag");
const {products,meta} = globalThis.ShopCatalog;
const idx = rag.index(products);
const ask = (q,state,plan)=>rag.run(idx,q,state,plan);
const browse = ()=>ask("目录里有哪些女士鞋款？给我看看图片、历史价格和已记录的尺码。");

test("catalog includes 779 unique ASINs and records snapshot provenance",()=>{
  assert.equal(idx.byId.size,779);
  assert.equal(meta.imageCount,778);
  assert.equal(meta.variantSizePriceCount,60);
  assert.equal(meta.snapshotDate,null);
});
test("8.5 shoes answer all requested tasks with four budget-qualified records",()=>{
  const result = ask("我想给女朋友买一双8.5码的女士鞋，预算50美元以内。请给我图片、历史价格和推荐理由，并列出颜色与尺码信息。");
  assert.equal(result.plan.max_price,50);
  assert.equal(result.plan.size_system,"US");
  assert.deepEqual(result.cards.map(c=>c.id),["B09S3TWKSC","B09RPRRNVP","B09QL82H1L","B09QKJHF4Q"]);
  for (const card of result.cards) {
    assert(card.price <= 5000 && card.images.length && card.reason);
    assert(card.facts.some(([key])=>key==="目标尺码"));
  }
  assert(result.notes.some(x=>x.includes("价格快照") && x.includes("趋势")));
});

test("a search reply puts price and size in plain language and labels price gaps",()=>{
  const result = ask("我想买一双 8.5 码的女士鞋，预算 50 美元以内。给我图片、历史价格和推荐理由，并列出颜色与尺码信息。");
  const paragraphs = rag.replyParagraphs(result);
  assert.match(paragraphs[0], /4 款符合筛选条件的女士鞋/);
  assert.match(paragraphs[0], /8\.5 码选项/);
  assert.match(paragraphs[0], /\$6\.99 到 \$37\.99/);
  assert(paragraphs.some(text=>text.includes("米色、黑色、金色")));
  assert(paragraphs.some(text=>text.includes("缺少按日期排列的历史价格")));
  assert(result.taskLabels.includes("核对尺码"));
});

test("a follow-up about these four products explains each recorded material and its gaps",()=>{
  const first = ask("找 50 美元以内的 8.5 码女士鞋，给我图片和尺码。");
  const result = ask("告诉我这四款鞋的面料分别是什么，用中文回答我。",first.state);
  const paragraphs = rag.replyParagraphs(result);
  assert.equal(result.plan.action,"detail");
  assert.deepEqual(result.cards.map(card=>card.id),first.cards.map(card=>card.id));
  assert(paragraphs.some(text=>text.includes("第 2 款") && text.includes("鞋面为网布") && text.includes("鞋底为橡胶")));
  assert(paragraphs.some(text=>text.includes("第 3 款") && text.includes("没有明确标注材质")));
});

test("a comparison starts with the verified price difference",()=>{
  const first = ask("找 50 美元以内的 8.5 码女士鞋，给我图片和尺码。");
  const result = ask("第一款和第三款哪个更便宜？差多少钱？",first.state);
  assert.match(rag.replyParagraphs(result)[0], /第 1 款的目录快照价更低.*相差 \$16\.30/);
});
test("women's shoe browse corrects the inaccurate breadcrumb",()=>{
  const result = browse();
  assert.equal(result.cards.length,6);
  assert(!result.cards.some(c=>c.id==="B094RBNS2K"));
  assert(result.cards.some(c=>c.price===8999));
});
test("beauty results respect category, budget, and include varied product types",()=>{
  const result = ask("从美妆个护里挑几件25美元以内的商品，给我图片，并说明怎么选。");
  assert.equal(result.cards.length,4);
  assert(result.cards.every(c=>c.category==="beauty" && c.price<=2500 && c.images.length && c.reason));
  assert(new Set(result.cards.map(c=>idx.byId.get(c.id).query)).size>=3);
});
test("details, comparison, per-size prices and recommendation preserve ordinals",()=>{
  const first = browse();
  const detail = ask("介绍第三款的颜色、材质和规格，资料缺失的地方也告诉我。",first.state);
  assert.equal(detail.cards[0].id,first.cards[2].id);
  assert.deepEqual(detail.state.resultIds,first.state.resultIds);
  assert(detail.cards[0].facts.length && detail.cards[0].gaps.length);
  const compare = ask("第一款和第三款哪个更便宜？差多少钱？它们的主要区别是什么？",detail.state);
  assert(compare.notes[0].includes(rag.money(Math.abs(first.cards[0].price-first.cards[2].price))));
  const variants = ask("刚才第二款记录了哪些尺码？这些尺码有各自的价格吗？",compare.state);
  assert.equal(variants.cards[0].id,first.cards[1].id);
  assert(variants.cards[0].gaps.some(x=>x.includes("独立标价未记录")));
  const reason = ask("我比较喜欢第一款。结合它的具体属性，说说选择它的理由和还需要确认的信息。",variants.state);
  assert.equal(reason.plan.action,"detail");
  assert.equal(reason.cards[0].id,first.cards[0].id);
  assert(reason.cards[0].reason);
  assert(ask("这款现在有货吗？",reason.state).cards[0].gaps.some(x=>x.includes("当前库存")));
});
test("size option and size chart are distinct evidence",()=>{
  const product = idx.byId.get("B09RPRRNVP");
  assert.equal(rag.sizeEvidence(product,"8.5","US").price,null);
  assert.equal(rag.sizeEvidence(product,"8.5","UK").kind,"chart");
});
test("inclusive, exclusive and combined budgets use cents",()=>{
  assert(ask("女士鞋 6.99 美元以内").cards.some(c=>c.price===699));
  assert(ask("找低于 6.99 美元的女士鞋").cards.every(c=>c.price<699));
  const out = ask("找三件美妆，合计预算20美元以内，给出图片");
  assert(out.cards.length && out.cards.reduce((n,c)=>n+c.price,0)<=2000);
  assert(out.notes.some(n=>n.includes("合计")));
});
test("compatibility and live evidence avoid unsupported claims",()=>{
  const search = ask("找 30 美元以内适配 iPhone 13 的手机壳，给我图片并说明兼容性。");
  assert(search.cards.every(c=>!/\biPhone (?:11|12)\b/i.test(c.name)));
  assert.equal(rag.compatibility({compatibility:["Compatible with iPhone 13 Pro Max"]},"iPhone 13").status,"unconfirmed");
  assert.equal(rag.compatibility({compatibility:["Compatible with iPhone 13 Pro Max"]},"iPhone 13 Pro").status,"unconfirmed");
  assert.equal(rag.compatibility({compatibility:["Not compatible with iPhone 13"]},"iPhone 13").status,"incompatible");
  const out = ask("B09RPRRNVP 的当前价格、库存和商品图");
  assert.equal(out.cards[0].id,"B09RPRRNVP");
  assert(out.notes.some(n=>n.includes("实时售价")));
  assert(out.cards[0].gaps.some(n=>n.includes("当前库存")));
});
test("invalid references and unknown ASINs return useful empty results",()=>{
  const missing = ask("介绍第9款的材质",browse().state);
  assert.equal(missing.cards.length,0);
  assert(missing.notes.some(x=>x.includes("没有第 9 款")));
  assert(!ask("查 B000000000 的价格").cards.length);
});
test("cloud planner preserves locally recognized hard constraints",()=>{
  const cloud = rag.makePlan({category:"beauty",max_price:200,tasks:["image"],terms:[]});
  const out = ask("从美妆个护找25美元以内的商品",{},cloud);
  assert(out.cards.length && out.cards.every(c=>c.price<=2500 && c.images.length));
  assert.throws(()=>ask("查询",{},{}),/Invalid planner output/);
});
test("live answers follow the model plan without merging constraints from local query rules",()=>{
  const plan = rag.makePlan({action:"search",category:"fashion",shoe:true,audience:"men",color:"black",tasks:["recommend"]});
  plan.required_terms = ["leather"];
  plan.excluded_terms = ["faux leather"];
  for (const question of ["我想买一双黑色男士皮鞋，请推荐并告诉我理由","找女士运动鞋，预算 1 美元"]) {
    const answer = rag.runModel(idx,question,{},plan);
    assert.equal(answer.plan.audience,"men");
    assert.equal(answer.plan.max_price,null);
    assert.deepEqual(answer.cards.map(c=>c.id),["B07CN9RZ1C"]);
    assert.ok(answer.cards[0].facts.some(([label,value,field])=>
      label === "筛选依据" && value === "leather" && field === "商品说明"));
  }
  assert.throws(()=>rag.runModel(idx,"男士皮鞋",{},null),/Invalid planner output/);
  const comparison = rag.runModel(idx,"比较第一款和第二款",{resultIds:["B07CN9RZ1C","B09S3TWKSC"]},
    rag.makePlan({action:"compare"}));
  assert.deepEqual(comparison.cards.map(card=>card.id),["B07CN9RZ1C","B09S3TWKSC"]);
});

test("model-specified evidence phrases must all match and exclusions block matching products",()=>{
  const sample = idx.byId.get("B07CN9RZ1C");
  const products = [
    {...sample,id:"B000000001",name:"Electric Kettle",category:"garden",shoe:false,description:"Stainless steel body and removable filter."},
    {...sample,id:"B000000002",name:"Electric Kettle",category:"garden",shoe:false,description:"Stainless steel body with plastic lid."},
    {...sample,id:"B000000003",name:"Electric Kettle",category:"garden",shoe:false,description:"Glass body and removable filter."},
  ];
  const plan = {...rag.makePlan({category:"garden",tasks:["recommend"]}),
    required_terms:["stainless steel","removable filter"],excluded_terms:["plastic lid"]};
  const catalog = rag.index(products);
  assert.deepEqual(rag.runModel(catalog,"找符合条件的水壶",{},plan).cards.map(c=>c.id),["B000000001"]);
  plan.required_terms = ["ceramic body"];
  assert.deepEqual(rag.runModel(catalog,"找符合条件的水壶",{},plan).cards,[]);
});

test("live compatibility searches require evidence for the model and requested product type",()=>{
  const sample = idx.byId.get("B098SV78BW");
  const products = [
    {...sample,id:"B000000001",name:"Protective case for iPhone 13",description:"",compatibility:["Designed for iPhone 13"]},
    {...sample,id:"B000000002",name:"Protective case for iPhone 13 Pro",description:"",compatibility:["Designed for iPhone 13 Pro"]},
    {...sample,id:"B000000003",name:"Adjustable phone stand",trail:"Phone Stands",description:"",compatibility:["Compatible with iPhone 13"]},
  ];
  const plan = {...rag.makePlan({category:"electronics",compatibility_target:"iPhone 13",tasks:["recommend"]}),
    required_terms:["case"]};
  const result = rag.runModel(rag.index(products),"找适配这台手机的保护壳",{},plan);
  assert.deepEqual(result.cards.map(card=>card.id),["B000000001"]);
  assert.ok(result.cards[0].facts.some(([label,value])=>label==="兼容线索" && value==="Designed for iPhone 13"));
});

test("workbench only presents prose received from Kaggle and logs a failed answer",async()=>{
  const source = fs.readFileSync(path.join(__dirname,"../web/app.js"),"utf8");
  const workflow = source.slice(source.indexOf("function answerEvidence("),source.indexOf("function historyDate("));
  const thread = {id:"thread",events:[],state:{}};
  const calls = [];
  const noop = ()=>{};
  let answerAvailable = false;
  let settingsShown = false;
  const plan = rag.makePlan({category:"fashion",audience:"men",shoe:true,color:"black",tasks:["recommend"]});
  const ctx = vm.createContext({thread,settings:null,processing:null,view:{kind:"chat"},threads:new Map(),idx,
    ShopRag:{runModel:rag.runModel},performance,TextEncoder,ConnectionError:Error,save:noop,updateComposer:noop,render:noop,
    scrollBottom:noop,newId:()=>"question",showSettings:()=>{ settingsShown = true; }, $:()=>({value:"",children:[]}),
    callPlanner:async (_config,_kernel,endpoint,data)=>{
      calls.push([endpoint,data]);
      if (endpoint === "/v1/plan") return {plan,adapter:true,generation_ms:30};
      if (answerAvailable) return {paragraphs:["可以先看这双 ECCO 乐福鞋。它有黑色选项，商品说明也提到了皮革鞋面。"],
        selections:[{position:2,quote:"full-grain ECCO leather",reason:"皮革鞋面符合你对男士皮鞋的要求。"}],generation_ms:20};
      throw Object.assign(new Error("Generation failed"),{plannerStatus:422,plannerStage:"model_answer"});
    }});
  vm.runInContext(workflow,ctx);
  const question = "能推荐黑色男士皮鞋吗？";
  await ctx.ask(question);
  assert(settingsShown);
  assert.equal(calls.length,0);
  assert.equal(thread.events.length,0);
  ctx.settings = {kernelId:"kernel",version:{}};
  await ctx.ask(question);
  assert.deepEqual(calls.map(([endpoint])=>endpoint),["/v1/plan","/v1/answer"]);
  const evidence = JSON.parse(calls[1][1].catalog);
  assert.deepEqual(evidence.tasks,["recommend"]);
  assert.deepEqual(evidence.products.map(item=>item.asin),["B094RBNS2K","B07CN9RZ1C"]);
  assert.match(evidence.products[1].description,/full-grain ECCO leather/);
  assert.equal(thread.events[0].answer,undefined);
  assert.equal(thread.events[0].issue,"answer_failed");
  assert.equal(thread.events[0].recalledPages[0].asin,"B094RBNS2K");
  assert.deepEqual(thread.state,{});
  answerAvailable = true;
  await ctx.ask(question);
  assert.match(thread.events[1].answer.reply_paragraphs[0],/可以先看这双 ECCO 乐福鞋/);
  assert.deepEqual(Array.from(thread.events[1].answer.cards,card=>[card.id,card.position]),[["B07CN9RZ1C",1]]);
  assert.equal(thread.events[1].answer.cards[0].modelReason,"皮革鞋面符合你对男士皮鞋的要求。");
  assert.equal(thread.events[1].answer.cards[0].reason,null);
  assert.deepEqual(Array.from(thread.state.resultIds),["B07CN9RZ1C"]);
  assert.equal(thread.events[1].answer.recalledPages.length,2);
  assert.equal(thread.events[1].generationMs,50);
});

test("answer shows check chips before prose, images, and catalog details",()=>{
  const source = fs.readFileSync(path.join(__dirname,"../web/app.js"),"utf8");
  const workflow = source.slice(source.indexOf("function scopedAnswerTasks("),source.indexOf("function renderBreadcrumbs("));
  const element = (tag,className,text)=>({tag,className,text,children:[],dataset:{},setAttribute(){},
    append(...items){this.children.push(...items);}});
  const render = vm.runInNewContext(workflow+"\nrenderTurn",{node:element,productCard:()=>element("button"),
    productEvidence:()=>element("article")});
  const turn = render({mode:"remote",adapter:true,answer:{reply_paragraphs:["一段连贯的回答。"],conditions:["黑色"],
    taskLabels:["核对颜色"],notes:["下单前请核对当前价格、库存及所选规格组合。"],cards:[{images:["example"]}]}});
  const body = turn.children[1].children[1];
  assert.deepEqual(body.children.map(item=>item.className),["reply-label","chips answer-checks","reply-bubble","answer-grid","reply-meta"]);
  assert.equal(body.children[1].tag,"div");
  assert.deepEqual(body.children[1].children.map(item=>[item.tag,item.text]),[["span","黑色"],["span","核对颜色"]]);
  assert.equal(body.children[4].children[0].tag,"details");
});

test("model reasons appear in the reply, with catalog options on the image cards",()=>{
  const source = fs.readFileSync(path.join(__dirname,"../web/app.js"),"utf8");
  const cardSource = source.slice(source.indexOf("function productCard("),source.indexOf("function productEvidence("));
  const turnSource = source.slice(source.indexOf("function scopedAnswerTasks("),source.indexOf("function renderBreadcrumbs("));
  const node = (tag,className,text)=>({tag,className,text,children:[],dataset:{},classList:{add(){}},setAttribute(){},
    append(...items){this.children.push(...items);},querySelector(){return this.children[0];}});
  const tile = (_label,_price,image)=>{
    const card = node("button",null,image);
    card.append(node("span","tile-copy"));
    return card;
  };
  const render = vm.runInNewContext(cardSource+turnSource+"\nrenderTurn",{node,tile,ShopRag:rag,
    productEvidence:()=>node("article")});
  const modelReason = "网面鞋面透气，适合平时步行。";
  for (const optionTasks of [["color","size"],["specs"]]) {
    const found = rag.runModel(idx,"女士鞋",{},rag.makePlan({audience:"women",shoe:true,size:"8.5",max_price:50,
      tasks:["image","price_history","recommend",...optionTasks]}));
    const sneaker = found.cards.find(card=>card.id==="B09RPRRNVP");
    const turn = render({mode:"remote",adapter:true,answer:{...found,
      reply_paragraphs:["用户要求推荐 8.5 码的鞋。","第一款凉鞋因网面透气适合日常步行。"],cards:[{...sneaker,modelReason}]}});
    const body = turn.children[1].children[1];
    const picture = body.children.find(item=>item.className==="answer-grid").children[0];
    assert.equal(picture.text,sneaker.images[0]);
    assert.deepEqual(picture.children[0].children.map(item=>item.text),[
      "颜色 · Black、Grey、Red","尺码 · 6.5、7、7.5、8、8.5、9"
    ]);
    const bubble = body.children.find(item=>item.className==="reply-bubble");
    assert.equal(bubble.children.length,2);
    assert.match(bubble.children[0].children[0].text,/ZSWWang Slip On Sneakers/);
    assert.ok(bubble.children[0].children[1].text.includes(modelReason));
    if (optionTasks.includes("color")) {
      assert.match(bubble.children[0].children[1].text,/\$15\.99.*Black、Grey、Red.*6\.5、7、7\.5、8、8\.5、9/);
    }
    assert.match(bubble.children[1].text,/缺少按日期排列的历史价格/);
    const verifiedQuote = "Lightweight Breathable Mesh Knit";
    const evidenceTurn = render({mode:"remote",adapter:true,answer:{...found,reply_paragraphs:["可以看看这款。"],
      cards:[{...sneaker,modelReason:null,facts:[...sneaker.facts,["推荐依据原文",verifiedQuote]]}]}});
    const evidenceBubble = evidenceTurn.children[1].children[1].children.find(item=>item.className==="reply-bubble");
    assert.match(evidenceBubble.children[0].children[1].text,/日常步行.*鞋面为网布/);
    const sizeOnlyTurn = render({mode:"remote",adapter:true,answer:{...found,cards:[{...sneaker,
      modelReason:"目录列出8.5码，预算内快照价$15.99满足要求。",
      facts:[...sneaker.facts,["推荐依据原文","8.5"]]}]}});
    const sizeOnlyBubble = sizeOnlyTurn.children[1].children[1].children.find(item=>item.className==="reply-bubble");
    assert.match(sizeOnlyBubble.children[0].children[1].text,/适合日常步行.*鞋面为网布/);
    assert.doesNotMatch(sizeOnlyBubble.children[0].children[1].text,/推荐理由 ·|满足要求/);
  }
});

test("option follow-ups show one answer and a catalog image with only current tasks",()=>{
  const source = fs.readFileSync(path.join(__dirname,"../web/app.js"),"utf8");
  const workflow = source.slice(source.indexOf("function scopedAnswerTasks("),source.indexOf("function renderBreadcrumbs("));
  const node = (tag,className,text)=>({tag,className,text,children:[],dataset:{},setAttribute(){},
    append(...items){this.children.push(...items);}});
  const render = vm.runInNewContext(workflow+"\nrenderTurn",{node,idx,ShopRag:rag,
    productCard:card=>node("button",null,card.images[0]),productEvidence:()=>node("article")});
  const question = "第二款有哪些颜色和可选尺码？目录能确认黑色和 8.5 码这个组合吗？";
  const state = {resultIds:["B09S3TWKSC","B09RPRRNVP","B09QL82H1L","B09QKJHF4Q"]};
  const rawPlan = rag.makePlan({action:"detail",refs:[2],color:"black",
    tasks:["color","size","price","price_history","image","recommend"]});
  const current = rag.runModel(idx,question,state,rawPlan);
  assert.deepEqual(current.plan.tasks,["color","size"]);
  assert.deepEqual(current.notes,[]);
  assert.ok(current.cards[0].images.length);
  assert.deepEqual(current.state.resultIds,state.resultIds);
  const colors = rag.runModel(idx,"第二款有哪些颜色？",state,rawPlan);
  assert.deepEqual(colors.plan.tasks,["color"]);

  const savedBeforeFix = {...current,plan:rawPlan,notes:[rag.priceHistoryNote],
    taskLabels:rawPlan.tasks.map(task=>rag.taskLabels[task]),cards:current.cards.map(card=>({...card,images:[]})),
    reply_paragraphs:["模型已经列出颜色和尺码，并说明组合无法确认。"]};
  for (const answer of [current,savedBeforeFix]) {
    const parts = render({question,answer,mode:"remote",adapter:true}).children[1].children[1].children;
    const chips = parts.find(item=>item.className==="chips answer-checks");
    assert.deepEqual(chips.children.map(item=>item.text),["第 2 款","核对颜色","核对尺码"]);
    const bubble = parts.find(item=>item.className==="reply-bubble");
    assert.equal(bubble.children.length,1);
    assert.match(bubble.children[0].children[1].text,/Black、Grey、Red.*8\.5.*无法确认「Black \/ 8\.5」/);
    assert.equal(parts.find(item=>item.className==="answer-grid").children[0].text,current.cards[0].images[0]);
  }

  const mixedQuestion = question + " 顺便说说鞋面材质。";
  const mixed = rag.runModel(idx,mixedQuestion,state,rawPlan);
  assert.deepEqual(mixed.plan.tasks,["color","size","material"]);
  mixed.reply_paragraphs = ["有 Black、Grey、Red，尺码包括 8.5。组合无法确认，目录标注鞋面为网布。"];
  const mixedParts = render({question:mixedQuestion,answer:mixed,mode:"remote",adapter:true}).children[1].children[1].children;
  assert.deepEqual(mixedParts.find(item=>item.className==="reply-bubble").children.map(item=>item.text),mixed.reply_paragraphs);
  const priceQuestion = question + " 再给我看图片和目录快照价，有历史价格吗？";
  const price = rag.runModel(idx,priceQuestion,state,rawPlan);
  assert.deepEqual(price.plan.tasks,["color","size","price","price_history","image"]);
  const priceParts = render({question:priceQuestion,answer:price,mode:"remote",adapter:true}).children[1].children[1].children;
  const priceBody = priceParts.find(item=>item.className==="reply-bubble").children;
  assert.equal(priceBody.length,2);
  assert.match(priceBody[0].children[1].text,/目录快照价 \$15\.99.*Black、Grey、Red/);
  assert.equal(priceBody[1].text,rag.priceHistoryNote);
});

test("replay changes a product type without reusing the preceding product",()=>{
  const state = {resultIds:["B01M7U6F8T"],active:1};
  const model = rag.makePlan({action:"detail",tasks:["recommend","compatibility"],terms:["phone case"],refs:[1],
    max_price:30,compatibility_target:"iPhone 13"});
  const result = rag.runModel(idx,"现在换成手机壳。30 美元以内，有哪款能确认适配 iPhone 13？",state,model);
  assert.equal(result.plan.action,"search");
  assert.deepEqual(result.plan.refs,[]);
  assert.deepEqual(result.plan.required_terms,["case"]);
  assert.deepEqual(result.cards,[]);
  const next = rag.runModel(idx,"刚才第一款也能用在 iPhone 13 Pro 上吗？",state,
    {...model,terms:[],tasks:["compatibility"]});
  assert.equal(next.plan.action,"detail");
  assert.equal(next.plan.compatibility_target,"iPhone 13 Pro");
  assert.match(next.cards[0].facts.find(([key])=>key==="兼容线索")[1],/iPhone 13 Pro/);
});

test("broad live recommendations diversify everyday catalogue aisles",()=>{
  const plan = rag.makePlan({category:"beauty",tasks:["image","recommend"],max_price:25,limit:2});
  const result = rag.runModel(idx,"挑两件美妆个护，分别说下用途",{},plan);
  assert.ok(result.cards.length >= 2);
  assert.ok(result.cards.every(card=>!card.trail.includes("Piercing & Tattoo")));
  assert.equal(new Set(result.cards.map(card=>card.trail.split("›")[1]?.trim())).size,result.cards.length);
});

test("separate color and size options do not prove a purchasable combination",()=>{
  const state = {resultIds:["B09RPRRNVP"]};
  const plan = rag.makePlan({action:"search",tasks:["size","color","price_history"],max_price:50,color:"black"});
  const result = rag.runModel(idx,"第一款有哪些颜色和尺码？能确认黑色和 8.5 码这个组合吗？",state,plan);
  assert.equal(result.plan.action,"detail");
  assert.equal(result.plan.max_price,null);
  assert.deepEqual(result.plan.tasks,["size","color"]);
  assert.equal(result.plan.size,"8.5");
  assert.equal(result.cards[0].combination.confirmed,false);
  assert.match(result.cards[0].combination.text,/无法确认「Black \/ 8.5」组合/);
});

test("follow-up evidence keeps the displayed positions and does not invent missing products",()=>{
  const source = fs.readFileSync(path.join(__dirname,"../web/app.js"),"utf8");
  const start = source.indexOf("function answerEvidence(");
  const answerEvidence = vm.runInNewContext(source.slice(start,source.indexOf("function selectedSearchAnswer(",start))+
    "\nanswerEvidence",{idx,TextEncoder});
  const state = {resultIds:["B09S3TWKSC","B09RPRRNVP","B09QL82H1L","B09QKJHF4Q"]};
  const compare = rag.runModel(idx,"第三款、第一款和第五款差多少钱？",state,
    rag.makePlan({action:"compare",refs:[3,1,5],tasks:["price"]}));
  const evidence = JSON.parse(answerEvidence(compare));
  assert.deepEqual(evidence.requested_positions,[3,1,5]);
  assert.deepEqual(evidence.products.map(item=>[item.position,item.snapshot_price_usd]),[[3,23.29],[1,6.99]]);
  assert.ok(evidence.notes.some(note=>note.includes("没有第 5 款")));
  assert.deepEqual(compare.state.resultIds,state.resultIds);
});

test("verified comparison answers the direction asked and handles ties and missing items",()=>{
  const action = rag.makePlan({action:"detail",refs:[1],tasks:["price_history"]});
  const question = "这两件里哪个更贵？贵了多少？";
  const state = {resultIds:["B09GLMTMHM","B08LD3XCPQ"]};
  const result = rag.runModel(idx,question,state,action);
  assert.deepEqual(result.plan.refs,[1,2]);
  assert(!result.plan.tasks.includes("price_history"));
  assert.match(rag.verifiedPriceComparison(result,question),/第 2 款.*更高.*\$0\.35/);
  const tied = {...result,cards:result.cards.map(card=>({...card,price:1000}))};
  assert.match(rag.verifiedPriceComparison(tied,question),/相同.*\$10\.00/);
  assert.match(rag.verifiedPriceComparison({...result,cards:result.cards.slice(0,1)},question),/第 2 款.*无法算出/);
  const sizeQuestion = "第一款和第二款的尺寸差多少？";
  const sizeResult = rag.runModel(idx,sizeQuestion,state,rag.makePlan({action:"compare",tasks:["specs"]}));
  assert.equal(rag.verifiedPriceComparison(sizeResult,sizeQuestion),null);
});

test("a no-match search clears the reference list once Kaggle accepts the result",()=>{
  const source = fs.readFileSync(path.join(__dirname,"../web/app.js"),"utf8");
  const select = vm.runInNewContext(source.slice(source.indexOf("function selectedSearchAnswer("),source.indexOf("async function ask("))+
    "\nselectedSearchAnswer");
  const q = "改找手机壳，有能适配 iPhone 13 的么？";
  const previous = {resultIds:["B01M7U6F8T"],active:1,lastQuestion:"手机支架"};
  const answer = rag.runModel(idx,q,previous,rag.makePlan({action:"detail",tasks:["compatibility"],terms:["phone case"],refs:[1]}));
  assert.match(answer.noMatch,/iPhone 13 的手机壳/);
  const displayed = select(answer,[],q);
  assert.equal(displayed.state.resultIds.length,0);
  assert.equal(displayed.state.active,null);
  assert.equal(displayed.state.lastQuestion,q);
  const next = rag.runModel(idx,"那刚才第一款有黑色吗？",displayed.state,rag.makePlan({action:"detail",tasks:["color"],refs:[1]}));
  assert.equal(next.cards.length,0);
});

test("answer text confirms only the exact recorded fit and avoids repeating catalog guarantees",()=>{
  const source = fs.readFileSync(path.join(__dirname,"../web/app.js"),"utf8");
  const answerLines = vm.runInNewContext(source.slice(source.indexOf("function scopedAnswerTasks("),source.indexOf("function renderTurn("))+
    "\nanswerLines",{ShopRag:rag});
  const q = "刚才第一款也能用在 iPhone 13 Pro 上吗？";
  const plan = rag.makePlan({action:"detail",tasks:["compatibility"],refs:[1]});
  const stand = rag.runModel(idx,q,{resultIds:["B01M7U6F8T"]},plan);
  stand.reply_paragraphs = ["无法确认与 iPhone 13 兼容。"];
  assert.match(answerLines(stand,q)[0].text,/明确列出 iPhone 13 Pro/);
  const unsupported = rag.runModel(idx,"第一款可以用在 iPhone 13 Pro 上吗？",{resultIds:["B09S3TWKSC"]},plan);
  unsupported.reply_paragraphs = ["当然兼容。"];
  assert.match(answerLines(unsupported,q)[0].text,/无法确认与 iPhone 13 Pro 兼容/);
  const beauty = rag.runModel(idx,"找舌刮器，说说用途",{},rag.makePlan({category:"beauty",terms:["tongue scraper"],tasks:["recommend"]}));
  const scraper = beauty.cards.find(card=>card.id === "B08LD3XCPQ");
  const lines = answerLines({...beauty,cards:[{...scraper,modelReason:"100% 有效清洁。"}]},"它的用途是什么？");
  assert.match(lines[0].text,/清洁舌面/);
  assert.doesNotMatch(lines[0].text,/100\s*%/);
});

test("splits have unique full inputs and isolated ASIN families and contexts",()=>{
  const dir = path.join(__dirname,"../data/sft");
  const assigned = JSON.parse(fs.readFileSync(path.join(dir,"asin-splits.json"),"utf8"));
  const groups = new Map(), inputs = new Set();
  for (const {group,split} of Object.values(assigned)) {
    assert.equal(groups.get(group) || split,split);
    groups.set(group,split);
  }
  for (const [split,len] of [["train",1246],["validation",156]]) {
    const rows = fs.readFileSync(path.join(dir,split+".jsonl"),"utf8").trim().split("\n").map(JSON.parse);
    assert.equal(rows.length,len);
    assert(rows.some(row=>row.expected.shoe));
    for (const row of rows) {
      assert(!inputs.has(row.messages[1].content));
      inputs.add(row.messages[1].content);
      for (const id of row.products) assert.equal(assigned[id].split,split);
    }
  }
});

test("the published evaluation inputs match the 156 paired cases and comparison digest",()=>{
  const root = path.join(__dirname,"..");
  const data = fs.readFileSync(path.join(root,"data/evaluation/webshop-new-156.jsonl"));
  const comparison = JSON.parse(fs.readFileSync(path.join(root,"docs/results/test/comparison.json"),"utf8"));
  assert.equal(require("node:crypto").createHash("sha256").update(data).digest("hex"),comparison.data_sha256);
  const rows = data.toString("utf8").trim().split("\n").map(JSON.parse);
  assert.equal(rows.length,156);
  assert.equal(new Set(rows.map(row=>row.id)).size,156);
  for (const row of rows) {
    assert.equal(JSON.parse(row.messages.at(-1).content).question,row.question);
    assert.equal(JSON.parse(row.paraphrase_messages.at(-1).content).question,row.paraphrase);
  }
});

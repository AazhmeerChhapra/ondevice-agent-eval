import json
C={json.loads(l)['id']:json.loads(l) for l in open('data/corpus.jsonl')}
items = [
 ("What is the default access level in Swift if you don't specify one?", ["AccessControl#4"], [["internal"]]),
 ("Which access level is the most open, allowing subclassing outside the defining module?", ["AccessControl#2"], [["open"]]),
 ("What keyword makes a closure escaping when passed to a function?", ["Closures#11"], [["@escaping"]]),
 ("What does an autoclosure do?", ["Closures#12"], [["delay","delays"],["evaluat"]]),
 ("How do you resolve a strong reference cycle between a closure and a class instance?", ["AutomaticReferenceCounting#10","AutomaticReferenceCounting#11","AutomaticReferenceCounting#12"], [["capture list"]]),
 ("When should you use an unowned reference instead of a weak reference?", ["AutomaticReferenceCounting#6","AutomaticReferenceCounting#5"], [["same lifetime","longer lifetime"]]),
 ("Are structures value types or reference types in Swift?", ["ClassesAndStructures#6"], [["value type"]]),
 ("Which operators check whether two constants refer to the same class instance?", ["ClassesAndStructures#8"], [["==="]]),
 ("How do you call several asynchronous functions in parallel?", ["Concurrency#3"], [["async let"]]),
 ("What keyword do you write before a call to an asynchronous function?", ["Concurrency#1"], [["await"]]),
 ("What is an actor in Swift concurrency?", ["Concurrency#9"], [["reference type"],["mutable state","one task at a time"]]),
 ("What does the defer statement do?", ["ControlFlow#15","ErrorHandling#8"], [["defer"],["leav","end of","exits"]]),
 ("Does a Swift switch statement fall through to the next case by default?", ["ControlFlow#7","ControlFlow#12"], [["fallthrough"]]),
 ("How do you check API availability before using a newer API?", ["ControlFlow#16"], [["#available"]]),
 ("What does a guard statement require?", ["ControlFlow#14"], [["else"]]),
 ("How can you iterate over all the cases of an enumeration?", ["Enumerations#3"], [["caseiterable"],["allcases"]]),
 ("What keyword marks a recursive enumeration case?", ["Enumerations#8"], [["indirect"]]),
 ("How does try? handle an error thrown by a function?", ["ErrorHandling#5"], [["nil"]]),
 ("What does try! do?", ["ErrorHandling#6"], [["runtime error"]]),
 ("What is two-phase initialization for classes?", ["Initialization#17"], [["phase"],["stored propert"]]),
 ("What keyword marks a convenience initializer?", ["Initialization#15"], [["convenience"]]),
 ("What is an associated type in a protocol?", ["Generics#10"], [["associatedtype"]]),
 ("What does a generic where clause let you do?", ["Generics#15"], [["requirement","constraint"]]),
 ("What protocol must a type conform to to be safely shared across concurrency domains?", ["Concurrency#11"], [["sendable"]]),
]
bad=0
for q,g,kw in items:
    txt=" ".join(C[x]['text'].lower() for x in g)
    for grp in kw:
        if not any(k in txt for k in grp):
            print("MISSING",q,grp); bad+=1
with open('data/eval_set.jsonl','w') as f:
    for i,(q,g,kw) in enumerate(items):
        f.write(json.dumps({"id":f"q{i+1:02d}","question":q,"gold_sections":g,"required_keywords":kw})+"\n")
print(len(items),"items, bad:",bad)

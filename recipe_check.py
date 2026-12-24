import sys; sys.path.insert(0,sys.argv[1]+"/studio/backend")
import core.data_recipe
from core.data_recipe.service import preview_recipe, validate_recipe
def go(name, extra, more=(), values=("a",)):
    recipe={"columns":[{"name":"n","column_type":"sampler","sampler_type":"category","params":{"values":list(values)}}, extra], **dict(more)}
    try: validate_recipe(recipe); print(name,"OK",preview_recipe(recipe,1)[0])
    except BaseException as e: print(name,"REFUSED",type(e).__name__,str(e)[:300].replace("\n"," "))
E1="{% if n %}{{ ({'t': n} | jsonpath('$.t'))[0] }}{% endif %}"
go("plain recipe",{"name":"o","column_type":"expression","expr":"hello {{ n }}"})
go("jsonpath in an if",{"name":"o","column_type":"expression","expr":E1})
go("jsonpath inline if",{"name":"o","column_type":"expression","expr":"{{ ({'t': n} | jsonpath('$.t'))[0] if n else 'none' }}"})
go("jsonpath in a processor",{"name":"o","column_type":"expression","expr":"x"},{"processors":[{"processor_type":"schema_transform","name":"t","template":{"y":E1}}]})
print("library loaded", any(m.startswith("jsonpath_rust_bindings.") for m in sys.modules))

"""
DIPLOMADOS_LANG_FACTORIZADO
"""

#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[ ]:





# In[2]:


from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.document_loaders import DirectoryLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain.chains import create_retrieval_chain
from docxtpl import DocxTemplate as DocTemp
import os

# Cargar variables de entorno
load_dotenv()

# Verificar si la API key se carga correctamente
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("API Key no encontrada. Asegúrate de que 'OPENAI_API_KEY' está definida en el archivo .env")

# Definición de constantes
diplomado = "Metodología de la investigación científica"
modulos = [
    "Introducción a la Investigación Científica",
    "Formulación del Problema de Investigación",
    "Marco Teórico",
    "Diseño de Investigación",
    "Análisis de Datos",
    "Comunicación de Resultados"
]

# Generación dinámica de preguntas
def generar_preguntas(diplomado, modulos):
    preguntas = [
        f"Cuales serían los objetivo principales del diplomado: {diplomado}",
        f"Especifica por favor a qué segmento de mercado está dirigido el diplomado de: {diplomado}",
        f"Explica la justificación con enfoque en la Razonabilidad, Oportunidad y Finalidad de proponer este diplomado de {diplomado}",
        f"Especificar, en menos de 100 palabras, si el diplomado {diplomado} será conducente a grados superiores o flexibles. Si no corresponde, poner solo el número de módulos.",
        f"Se deben describir los eventos, hechos, sucesos y la explicación del contexto en el que se inserta el Proyecto Académico. Se debe hacer referencia a si existen antecedentes (nacionales y/o internacionales) que hayan abordado el tema y cuáles fueron los alcances de diplomados similares al diplomado de {diplomado}",
        f"Deben explicarse los motivos y las razones que impulsan el desarrollo del diplomado {diplomado}, tomando en cuenta las necesidades y demandas identificadas, y describiendo los elementos que justifican la realización del mismo. Para que sea correcta y completa la justificación es importante que contemple tres requisitos:\nDebe sustentarse en un diagnóstico.\nDebe explicar la prioridad y urgencia del proyecto académico, indicando las necesidades y demandas sociales que pretende responder, considerando, entre otros, razones académicas, sociales, políticas, técnicas, etc.\nConcluir con las argumentaciones que demuestren la razonabilidad, oportunidad así como la finalidad académica y financiera que fundamenten por qué el mismo sería un proyecto viable.",
        f"A quienes se dirige este diplomado? Quienes serían los posibles estudiantes que se beneficiarían con el diplomado de {diplomado}?",
        f"Debe sustentarse la demanda de este diplomado de {diplomado} en alguno de los siguientes ítems:\nAnálisis de la competencia local e internacional si hubiera,\nEncuesta de intención de interés del proyecto académico,\nListado de preinscritos, si hubiera \nSolo en los proyectos académicos a medida, en los que se responde a una demanda específica, se debe especificar para quiénes y para cuántos será el proyecto académico; en este caso deberán adjuntar un documento de respaldo.",
        f"Se debe mencionar las intenciones educativas que se propone conseguir con el diplomado de {diplomado} durante los procesos de enseñanza y aprendizaje, así como al finalizar los mismos. Deben ser formulados en términos de lo que desea alcanzar el proyecto académico. Es importante que los propósitos contemplen de manera explícita la formación integral que se desarrollará en el curso y que incluirá, además de lo profesional y técnico, los ideales, principios y actitudes católicos.",
        f"Cual sería el propósito general de este diplomado de {diplomado}?",
        f"Cuales serían los objetivos específicos de este diplomado de {diplomado}?",
        f"Describir las características generales del posible estudiante, formación, conocimientos y experiencias previas que desee participar del diplomado de {diplomado}",
        f"Cuales serían o como describe el conjunto de conocimientos, habilidades y actitudes que el estudiante logrará al concluir el diplomado de {diplomado}. Su formulación debe ser congruente con el propósito del proyecto académico, en tanto son las intenciones educativas que se propone conseguir con él durante los procesos de aprendizaje y al finalizar los mismos.",
    ]

    for i, modulo in enumerate(modulos, start=1):
        preguntas.append(f"Comente en pocas palabras cuál sería el propósito de enseñar el módulo {modulo} dentro del diplomado de {diplomado}")
        preguntas.append(f"Comente cuáles serían las cinco principales lecciones que se dictarían en este módulo de {modulo} dentro de este diplomado de {diplomado}")
        preguntas.append(f"Comente en pocas líneas cuáles serían las principales actividades para enseñar adecuadamente el módulo de {modulo} dentro del diplomado de {diplomado}")

    preguntas.extend([
        f"Cuales serían las estrategias y técnicas didácticas para utilizar en el diplomado de {diplomado}, de tal modo, que estén más acordes y sean más pertinentes al desarrollo y logro del perfil de graduación. Se deben priorizar didácticas activas que faciliten el desarrollo de saberes teóricos, prácticos y actitudinales, lo mismo que su articulación en la resolución de problemas y situaciones del campo laboral. También habrá de explicarse el uso que se le dará a la plataforma virtual.",
        f"Cual será la metodología de evaluación para cada módulo dentro de este diplomado de {diplomado}, considerando los siguientes lineamientos:\nCada módulo se evaluará de forma independiente.\nRespecto a la calificación: 70 sobre 100 determina aprobación y 0 a 69 especifica reprobación.\nEn los proyectos académicos presenciales o sincrónicos se requiere el 80% de asistencia mínima.\nTodos los módulos deben ser evaluados y aprobados.\nEn caso de reprobar el módulo o materia, el postgraduante tiene la posibilidad de una segunda instancia.\nTodo proyecto académico de postgrado debe especificar un trabajo final de grado.",
        f"Se deben detallar todos los recursos académicos didácticos que se necesitan, como también las inversiones a realizar para llevar adelante el diplomado de {diplomado}. Ej. software, laboratorios para la plataforma que se tiene y las que requieren suscripciones específicas.",
        f"El diplomado de {diplomado}, se acerca a cuál de las siguientes líneas de investigación.\nFamilia y comunidad \nÉtica y moral  \nDesarrollo humano integral: Derechos humanos, salud y educación \nCiencia, tecnología e innovación \nCrecimiento equitativo, desarrollo inclusivo, emprendimiento y productividad \nMedio ambiente, recursos naturales y energías \nCulturas y patrimonio \nInstitucionalidad, relaciones internacionales y soberanía.",
        f"Se debe detallar cada uno de los mecanismos que se utilizarán para que se disminuya la deserción y la mora del diplomado de {diplomado}, estas deben ser definidas juntamente con cada dirección o coordinación de postgrado regional."
    ])

    return preguntas

# Generación dinámica de nombres de variables
def generar_nombres_variables(modulos):
    nombres_variables = [
        "ObjetivosdelProyecto", "PoblaciónObjetivo", "Justificación", "EstructuraCurricular", "Antecedentes",
        "Justificacion", "Publicoobjetivo", "Estudiodemercado", "Propositosdelproyecto", "Propositogeneral",
        "Propositoespecifico", "Perfildeingreso", "Perfildegraduado"
    ]

    for i in range(1, len(modulos) + 1):
        nombres_variables.extend([f"Porpositodelmodulo{i}", f"Contenidominimomodulo{i}", f"Actividadesdidácticas{i}"])

    nombres_variables.extend([
        "Metdologiadidacticadeformacion", "medodologiadeevaluacion", "recursosdeinfraestructura",
        "lineasdeinvestigacion", "mecanismosdedesercionymora"
    ])

    return nombres_variables

def get_documents_from_doc(direc):
    loader = DirectoryLoader(direc, glob="*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
    splitDocs = splitter.split_documents(docs)
    print(f"Documentos divididos en {len(splitDocs)} fragmentos.")
    return splitDocs

def create_db(docs):
    embeddings = OpenAIEmbeddings(api_key=api_key)  # Asegúrate de pasar la API key aquí
    vectorStore = FAISS.from_documents(docs, embedding=embeddings)
    return vectorStore

def create_chain(vectorStore):
    llm = ChatOpenAI(api_key=api_key, model="gpt-4", temperature=0.4, verbose=True)  # Asignar la API key al modelo
    prompt = ChatPromptTemplate.from_template("""Responde a las preguntas del usuario:
                                            Contexto: {context} 
                                            Pregunta: {input}
                                            """)

    chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    retriever = vectorStore.as_retriever(search_kwargs={"k": 2})
    return create_retrieval_chain(retriever, chain)

def proceso(direc):
    docs = get_documents_from_doc(direc)
    vectorStore = create_db(docs)
    return create_chain(vectorStore)

# Ejecución principal
if __name__ == "__main__":
    direc = r"C:\Users\HP\Desktop\PROPUESTAS DE DIPLOMADO\PROPUESTAS DE DIPLOMADO A POS-GRADO\MODIFICADOS"
    path_in = r"C:\Users\HP\Desktop\PROPUESTAS DE DIPLOMADO\PROPUESTAS DE DIPLOMADO A POS-GRADO\Ficha Técnica TEMPLATE.docx"
    path_out = r"C:\Users\HP\Desktop\PROPUESTAS DE DIPLOMADO\PROPUESTAS DE DIPLOMADO A POS-GRADO\PROPUESTAS\INVESTIGACION_CIENTIFICA\{}.docx".format(diplomado)

    # Verificar si las rutas de entrada y salida existen
    if not os.path.exists(direc):
        print(f"Directorio no encontrado: {direc}")
    elif not os.path.exists(path_in):
        print(f"Archivo de plantilla no encontrado: {path_in}")
    else:
        # Generar preguntas y nombres de variables
        preguntas = generar_preguntas(diplomado, modulos)
        nombres_variables = generar_nombres_variables(modulos)

        # Crear la cadena de procesamiento
        chain = proceso(direc)
        respuestas = [chain.invoke({"input": pregunta})["answer"] for pregunta in preguntas]

        # Crear diccionario de variables
        dic_variables = dict(zip(nombres_variables, respuestas))

        try:
            # Generar el documento Word
            doc = DocTemp(path_in)
            doc.render(dic_variables)
            doc.save(path_out)
            print(f"Documento guardado exitosamente en {path_out}")
        except Exception as e:
            print(f"Error al guardar el documento: {e}")


# In[ ]:





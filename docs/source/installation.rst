Installation
============

Requirements
------------

- Python >= 3.10
- NumPy >= 2.0

Install from PyPI
-----------------

.. code-block:: bash

   pip install fairkit

Optional dependencies
---------------------

For statistical tests (p-values, confidence intervals):

.. code-block:: bash

   pip install fairkit[stats]

For visualizations:

.. code-block:: bash

   pip install fairkit[viz]

Install all optional dependencies:

.. code-block:: bash

   pip install fairkit[stats,viz]

Install from source
-------------------

.. code-block:: bash

   git clone https://github.com/laclauc/fairkit
   cd fairkit
   pip install -e ".[dev]"
